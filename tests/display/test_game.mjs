import assert from "node:assert/strict";
import test from "node:test";
import { createGame, placeStone, statusLine } from "../../src/display/static/game.js";

test("opening, double turns, and history are tracked locally", () => {
  const game = createGame();
  assert.equal(statusLine(game), "Black (X) to place 1 stone.");
  for (const [action, player, left] of [[0, -1, 2], [19, -1, 1], [20, 1, 2]]) {
    placeStone(game, action);
    assert.equal(game.current_player, player);
    assert.equal(game.stones_left, left);
  }
  assert.deepEqual(game.history, [[1, 0, 0], [-1, 1, 0], [-1, 1, 1]]);
  assert.deepEqual(game.last_move, [1, 1]);
  assert.equal(statusLine(game), "Black (X) to place 1st of 2 stones.");
});

test("invalid actions leave the position unchanged", () => {
  const game = createGame();
  placeStone(game, 0);
  const before = structuredClone(game);
  for (const action of [0, -1, 361, 1.5, true, "1", null, undefined]) {
    assert.throws(() => placeStone(game, action));
    assert.deepEqual(game, before);
  }
});

test("a win on the first stone ends the turn immediately", () => {
  const game = createGame(9);
  for (const action of [0, 9, 11, 1, 2, 13, 15, 3, 4, 18, 20, 5]) placeStone(game, action);
  assert.equal(game.done, true);
  assert.equal(game.winner, 1);
  assert.equal(game.stones_left, 1);
  assert.equal(statusLine(game), "Black (X) wins!");
  const before = structuredClone(game);
  assert.throws(() => placeStone(game, 6));
  assert.deepEqual(game, before);
});

for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
  test(`recognizes both players' lines in direction ${dr},${dc}, including overlines`, () => {
    for (const player of [1, -1]) {
      const game = createGame(9);
      game.current_player = player;
      // Bridge two runs into seven stones, counting both sides of the new stone.
      for (const offset of [-3, -2, -1, 1, 2, 3]) game.board[4 + offset * dr][4 + offset * dc] = player;
      placeStone(game, 4 * 9 + 4);
      assert.equal(game.done, true);
      assert.equal(game.winner, player);
    }
  });
}

test("a full board without six is a draw", () => {
  const game = createGame(1);
  placeStone(game, 0);
  assert.equal(game.done, true);
  assert.equal(game.winner, 0);
  assert.equal(statusLine(game), "Draw!");
});

test("new games and tabs have independent positions", () => {
  const first = createGame(9);
  const second = createGame(9);
  placeStone(first, 0);
  assert.deepEqual(second, createGame(9));
  assert.equal(second.board[0][0], 0);
  for (const size of [0, 20, 1.5, true]) assert.throws(() => createGame(size));
});
