// Browser-owned game rules. One action places one stone, including for AI turns.
export function createGame(size = 19) {
  if (!Number.isInteger(size) || size < 1 || size > 19) {
    throw new Error("Board size must be an integer from 1 to 19.");
  }
  return {
    size,
    win_length: 6,
    board: Array.from({ length: size }, () => Array(size).fill(0)),
    current_player: 1,
    stones_left: 1,
    move_count: 0,
    done: false,
    winner: null,
    last_move: null,
    history: [],
  };
}

export function placeStone(state, action) {
  if (state.done) throw new Error("Game is over. Start a new game.");
  if (!Number.isInteger(action) || action < 0 || action >= state.size ** 2) {
    throw new Error("That move is off the board.");
  }
  const row = Math.floor(action / state.size);
  const col = action % state.size;
  if (state.board[row][col] !== 0) throw new Error("That intersection is occupied.");

  const player = state.current_player;
  state.board[row][col] = player;
  state.last_move = [row, col];
  state.history.push([player, row, col]);
  state.move_count++;
  state.stones_left--;

  for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
    let count = 1;
    for (const sign of [1, -1]) {
      let r = row + sign * dr;
      let c = col + sign * dc;
      while (r >= 0 && r < state.size && c >= 0 && c < state.size && state.board[r][c] === player) {
        count++;
        r += sign * dr;
        c += sign * dc;
      }
    }
    if (count >= state.win_length) {
      state.done = true;
      state.winner = player;
      return;
    }
  }
  if (state.move_count === state.size ** 2) {
    state.done = true;
    state.winner = 0;
  } else if (state.stones_left === 0) {
    state.current_player = -player;
    state.stones_left = 2;
  }
}

export function statusLine(state) {
  const name = state.current_player === 1 ? "Black (X)" : "White (O)";
  if (state.done) {
    if (state.winner === 0) return "Draw!";
    return `${state.winner === 1 ? "Black (X)" : "White (O)"} wins!`;
  }
  if (state.move_count === 0) return `${name} to place 1 stone.`;
  return `${name} to place ${state.stones_left === 2 ? "1st" : "2nd"} of 2 stones.`;
}
