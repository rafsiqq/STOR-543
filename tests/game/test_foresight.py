# builtin

# external
import numpy as np
import pytest
import torch
import yaml

# internal
from scripts import blocking_gate, pretrain_foresight
from src.game.agent import TacticalAgent
from src.game.agent.tactical import blockers_needed, forcing_sets, tactical_scores, winning_windows
from src.game.constants import BOARD_SIZE, MODEL_IN_DIM, POLICY_OUT_DIM
from src.game.elements import GameState
from src.game.models import GameObservationEncoder
from src.game.train.foresight_data import generate, mover, observe, play_game
from src.game.train.initialization import initialize_model
from src.game.models import build_model


TWO_OPEN_THREES = [(3, 4), (3, 5), (3, 6), (8, 4), (8, 5), (8, 6)]
SCATTERED = [(0, 0), (0, 12), (12, 0), (12, 12), (0, 6), (12, 6)]


def board_with(mine=(), theirs=()):
    board = np.zeros((BOARD_SIZE, BOARD_SIZE))
    for cell in mine:
        board[cell] = 1
    for cell in theirs:
        board[cell] = 2
    return board


def live_fours(board, player):
    cells, windows = board.reshape(-1), winning_windows(BOARD_SIZE)
    own = (cells == player)[windows].sum(axis=1)
    other = ((cells != 0) & (cells != player))[windows].sum(axis=1)
    return windows[(own >= 4) & (other == 0)]


def play_turn(board, player, **options):
    agent = TacticalAgent(generator=torch.Generator().manual_seed(0), **options)
    for stones_left in (2, 1):
        board.reshape(-1)[agent.choose(board, player, stones_left)] = player


def test_blockers_needed_counts_the_stones_that_stop_every_threat():
    empty = np.ones(POLICY_OUT_DIM, dtype=bool)
    assert blockers_needed(np.empty((0, 6), dtype=np.int64), empty) == 0
    open_four = board_with(theirs=[(5, col) for col in range(4, 8)])
    assert blockers_needed(live_fours(open_four, 2), open_four.reshape(-1) == 0) == 2
    capped = board_with(mine=[(5, 3)], theirs=[(5, col) for col in range(4, 8)])
    assert blockers_needed(live_fours(capped, 2), capped.reshape(-1) == 0) == 1
    double = board_with(theirs=[(5, col) for col in range(4, 8)] + [(9, col) for col in range(4, 8)])
    assert blockers_needed(live_fours(double, 2), double.reshape(-1) == 0) == 3


def test_foresight_builds_a_double_threat_the_plain_player_does_not():
    plain, ahead = (board_with(mine=TWO_OPEN_THREES, theirs=SCATTERED) for _ in range(2))
    assert forcing_sets(ahead.reshape(-1), 1, 2)
    play_turn(plain, 1)
    play_turn(ahead, 1, foresight=True)
    assert blockers_needed(live_fours(ahead, 1), ahead.reshape(-1) == 0) == 3
    assert blockers_needed(live_fours(plain, 1), plain.reshape(-1) == 0) < 3


def test_foresight_defuses_an_opponent_double_threat_before_it_exists():
    board = board_with(mine=SCATTERED[:5] + [(8, 3)], theirs=TWO_OPEN_THREES)
    assert forcing_sets(board.reshape(-1), 2, 2)
    play_turn(board, 1, foresight=True)
    assert not forcing_sets(board.reshape(-1), 2, 2)


def test_foresight_blocks_fours_soundly_and_accepts_read_only_boards():
    board = board_with(mine=[(0, 0), (12, 12), (0, 12)], theirs=[(5, col) for col in range(4, 8)])
    board.setflags(write=False)
    scores = tactical_scores(board, 1, 2, foresight=True)
    assert set(np.flatnonzero(scores == scores.max())) == {5 * BOARD_SIZE + 3, 5 * BOARD_SIZE + 8}
    threes = board_with(mine=SCATTERED, theirs=TWO_OPEN_THREES)
    threes.setflags(write=False)
    assert np.isfinite(tactical_scores(threes, 1, 2, foresight=True).max())


def test_foresight_is_off_by_default():
    board = board_with(mine=TWO_OPEN_THREES, theirs=SCATTERED)
    assert np.array_equal(tactical_scores(board, 1, 2), tactical_scores(board, 1, 2, foresight=False))
    assert TacticalAgent().foresight is False


def test_generated_games_are_deterministic_legal_and_encoded_like_the_trainer():
    observations, targets, weights, outcomes = play_game(7)
    again = play_game(7)
    assert all(np.array_equal(first, second) for first, second in zip((observations, targets, weights, outcomes), again))
    count = len(weights)
    assert observations.shape == (count, MODEL_IN_DIM) and targets.shape == (count, POLICY_OUT_DIM)
    occupied = observations[:, :POLICY_OUT_DIM] | observations[:, POLICY_OUT_DIM:2 * POLICY_OUT_DIM]
    assert targets.any(axis=1).all() and not (targets & occupied).any()
    assert set(np.unique(weights)) <= {1.0, 4.0} and set(np.unique(outcomes)) <= {-1.0, 0.0, 1.0}
    cells, generator = np.zeros(POLICY_OUT_DIM), np.random.default_rng(0)
    for stones in range(9):
        state = GameState(cells.reshape(BOARD_SIZE, BOARD_SIZE).copy())
        assert state.get_player_index() == mover(stones)
        assert np.array_equal(GameObservationEncoder().encode(state).numpy()[0], observe(cells, mover(stones)).astype(np.float32))
        cells[generator.choice(np.flatnonzero(cells == 0))] = mover(stones)


def test_shards_are_written_once_and_reused(tmp_path):
    generate(tmp_path, shards=2, games_per_shard=2, workers=1)
    first = {path.name: path.stat().st_mtime_ns for path in tmp_path.glob("shard_*.pt")}
    generate(tmp_path, shards=2, games_per_shard=2, workers=1)
    assert len(first) == 2
    assert first == {path.name: path.stat().st_mtime_ns for path in tmp_path.glob("shard_*.pt")}


def test_pretraining_resumes_and_its_output_initializes_a_model(tmp_path):
    model_kwargs = {"architecture": "restnet", "channels": 8, "blocks": 1, "layers": 1, "attention_heads": 2}
    config = {
        "run_dir": str(tmp_path / "run"), "data_dir": str(tmp_path / "data"), "save_path": str(tmp_path / "out/model.pt"),
        "shards": 2, "games_per_shard": 3, "workers": 1, "device": "cpu", "seed": 1, "epochs": 1, "batch_size": 4,
        "learning_rate": 0.001, "value_loss_weight": 0.5, "save_every": 2, "model_kwargs": model_kwargs,
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    pretrain_foresight.main([str(path)])
    first = torch.load(tmp_path / "run/state.pt")
    assert first["step"] > 0 and (tmp_path / "out/model.pt").is_file()
    path.write_text(yaml.safe_dump(config | {"epochs": 2, "save_path": str(tmp_path / "out/longer.pt")}))
    pretrain_foresight.main([str(path)])
    assert torch.load(tmp_path / "run/state.pt")["step"] == 2 * first["step"]
    model = build_model("ppo", None, **model_kwargs)
    initialize_model(model, tmp_path / "out/longer.pt", device="cpu")
    saved = torch.load(tmp_path / "out/longer.pt")
    assert saved["algorithm"] == "ppo" and [entry["step"] for entry in saved["history"]][-1] == 2 * first["step"]


def test_gate_reports_blocked_fours_and_how_games_end():
    choose = TacticalAgent(generator=torch.Generator().manual_seed(0)).choose
    assert set(blocking_gate.clutter_test(choose, np.random.default_rng(0), trials=4).values()) == {4}
    tally = blocking_gate.games(choose, {"foresight": True}, 2, np.random.default_rng(0))
    assert sum(tally.values()) == 2 and tally["missed_block"] == 0
