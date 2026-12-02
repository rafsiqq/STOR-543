import { createGame, placeStone, statusLine } from "./game.js";

let METHODS = {};
let GROUPS = {};

const LETTERS = "ABCDEFGHJKLMNOPQRST";
const board = document.querySelector("#board");
const error = document.querySelector("#error");
const reset = document.querySelector("#reset");
const size = document.querySelector("#size");
const pickers = {
  1: { method: document.querySelector("#black-method"), network: document.querySelector("#black-network"), mode: document.querySelector("#black-mode") },
  [-1]: { method: document.querySelector("#white-method"), network: document.querySelector("#white-network"), mode: document.querySelector("#white-mode") },
};
let state = createGame(Number(size.value));
let busy = false;
let ready = false;

const selected = (player) => METHODS[pickers[player].network.value];
const supportsSize = (id) => METHODS[id].board_sizes.includes(state.size);

function fillNetworks(picker) {
  const ids = GROUPS[picker.method.value];
  const shared = (network) => ids.filter(id => METHODS[id].network === network).length > 1;
  picker.network.replaceChildren();
  for (const id of ids) {
    const { name, network } = METHODS[id];
    picker.network.add(new Option(network === null ? "No network" : shared(network) ? `${network} · ${name}` : network, id));
  }
  picker.network.value = ids.find(supportsSize) ?? ids[0];
}

for (const picker of Object.values(pickers)) {
  picker.method.addEventListener("change", () => fillNetworks(picker));
  for (const select of Object.values(picker)) {
    select.addEventListener("change", () => {
      error.hidden = true;
      render();
      playComputerTurns();
    });
  }
}

async function initializeMethods() {
  try {
    const response = await fetch('/api/methods');
    if (!response.ok) throw new Error('Could not load available players. Refresh to retry.');
    METHODS = Object.fromEntries((await response.json()).map(method => [method.id, method]));
  } catch (cause) {
    // Local human play remains usable if method discovery is unavailable.
    METHODS = { human: {
      name: 'Human', input: 'human', method: 'Human', network: null,
      board_sizes: Array.from({ length: 19 }, (_, i) => i + 1),
    } };
    error.textContent = cause.message;
    error.hidden = false;
  }
  GROUPS = {};
  for (const [id, method] of Object.entries(METHODS)) (GROUPS[method.method] ??= []).push(id);
  for (const picker of Object.values(pickers)) {
    for (const [name, ids] of Object.entries(GROUPS)) {
      const sizes = new Set(ids.flatMap(id => METHODS[id].board_sizes));
      const only = sizes.size === 1 ? [...sizes][0] : null;
      picker.method.add(new Option(only ? `${name} (${only} × ${only})` : name, name));
    }
    picker.method.value = 'Human';
    fillNetworks(picker);
  }
  ready = true;
  render();
}

async function request(route, body) {
  const response = await fetch(route, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!response.ok) {
    const data = await response.json();
    throw new Error(typeof data.detail === "string" ? data.detail : "Invalid request. Check your input.");
  }
  return response.json();
}

async function playComputerTurns() {
  if (!ready || busy || state.done || selected(state.current_player).input === "human") return;
  busy = true;
  error.hidden = true;
  render();
  try {
    while (!state.done) {
      const method = selected(state.current_player);
      if (method.input === "human") break;
      const result = await request(method.route, {
        board: state.board,
        current_player: state.current_player,
        stones_left: state.stones_left,
        mode: pickers[state.current_player].mode.value,
      });
      // AI output is a suggestion; frontend rules check every move.
      placeStone(state, result.action);
      render();
    }
  } catch (cause) {
    error.textContent = cause.message;
    error.hidden = false;
  } finally {
    busy = false;
    render();
  }
}

function render() {
  board.setAttribute("aria-busy", String(busy));
  reset.disabled = busy || !ready;
  size.disabled = busy || !ready;
  for (const picker of Object.values(pickers)) {
    for (const option of picker.method.options) option.disabled = !GROUPS[option.value].some(supportsSize);
    if (picker.method.selectedOptions[0]?.disabled) {
      picker.method.value = 'Human';
      fillNetworks(picker);
    }
    for (const option of picker.network.options) option.disabled = !supportsSize(option.value);
    if (picker.network.selectedOptions[0]?.disabled) {
      picker.network.value = GROUPS[picker.method.value].find(supportsSize);
    }
    picker.method.disabled = busy || !ready;
    picker.network.disabled = busy || !ready || picker.network.options.length < 2;
    picker.mode.hidden = METHODS[picker.network.value]?.network == null;
    picker.mode.disabled = busy || !ready || picker.mode.hidden;
  }
  document.querySelector("#status").textContent = statusLine(state);
  document.querySelector("#move-count").textContent = `${state.move_count} ${state.move_count === 1 ? "stone" : "stones"} played`;
  const indicator = document.querySelector("#turn-stone");
  indicator.className = `turn-stone ${state.current_player === 1 ? "black" : "white"}`;
  indicator.hidden = state.done;
  const method = selected(state.current_player);

  // Reuse cells so placing stones preserves keyboard focus.
  if (board.children.length !== state.size ** 2) {
    board.replaceChildren();
    board.style.setProperty("--size", state.size);
    for (let action = 0; action < state.size ** 2; action++) {
      const point = document.createElement("button");
      point.type = "button";
      point.className = "point";
      point.dataset.action = action;
      board.append(point);
    }
  }
  for (const point of board.children) {
    const action = Number(point.dataset.action);
    const row = Math.floor(action / state.size);
    const col = action % state.size;
    const value = state.board[row][col];
    const last = state.last_move?.[0] === row && state.last_move?.[1] === col;
    point.className = ["point", row === 0 && "top", col === 0 && "left",
      row === state.size - 1 && "bottom", col === state.size - 1 && "right", last && "last"].filter(Boolean).join(" ");
    point.disabled = !ready || busy || state.done || value !== 0 || method?.input !== "human";
    point.setAttribute("aria-label", `${LETTERS[col]}${row + 1}: ${value === 1 ? "Black" : value === -1 ? "White" : "empty"}${last ? ", last move" : ""}`);
    point.replaceChildren();
    if (value !== 0) {
      const stone = document.createElement("span");
      stone.className = `stone ${value === 1 ? "black" : "white"}`;
      point.append(stone);
    }
  }

  const history = document.querySelector("#history");
  history.replaceChildren();
  history.start = state.move_count;
  for (const [player, row, col] of state.history.slice(-6).reverse()) {
    const item = document.createElement("li");
    item.textContent = `${player === 1 ? "Black" : "White"} · ${LETTERS[col]}${row + 1}`;
    history.append(item);
  }
  document.querySelector("#empty-history").hidden = state.move_count !== 0;
}

board.addEventListener("click", (event) => {
  const point = event.target.closest("button[data-action]");
  if (!point || point.disabled || busy || !state || state.done) return;
  const method = selected(state.current_player);
  if (method.input !== "human") return;
  try {
    placeStone(state, Number(point.dataset.action));
    error.hidden = true;
    render();
    playComputerTurns();
  } catch (cause) {
    error.textContent = cause.message;
    error.hidden = false;
  }
});

function startNewGame() {
  state = createGame(Number(size.value));
  error.hidden = true;
  render();
  playComputerTurns();
}

reset.addEventListener("click", startNewGame);
size.addEventListener("change", startNewGame);

initializeMethods();
