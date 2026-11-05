// UI method registry. Add computer methods here once their API schema is ready.
const METHODS = {
  human: { name: "Human", input: "human", route: "/api/move" },
};

const LETTERS = "ABCDEFGHJKLMNOPQRST";
const board = document.querySelector("#board");
const error = document.querySelector("#error");
const reset = document.querySelector("#reset");
const size = document.querySelector("#size");
const selectors = {
  1: document.querySelector("#black-method"),
  [-1]: document.querySelector("#white-method"),
};
let state = null;
let busy = false;

for (const select of Object.values(selectors)) {
  for (const [id, method] of Object.entries(METHODS)) {
    select.add(new Option(method.name, id));
  }
  select.addEventListener("change", render);
}

async function request(route, body) {
  const response = await fetch(route, body === undefined
    ? { cache: "no-store" }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!response.ok) {
    const data = await response.json();
    throw new Error(typeof data.detail === "string" ? data.detail : "Invalid request. Check your input.");
  }
  return response.json();
}

async function update(route, body) {
  if (busy) return;
  busy = true;
  error.hidden = true;
  render();
  try {
    state = await request(route, body);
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
  reset.disabled = busy;
  size.disabled = busy;
  for (const select of Object.values(selectors)) select.disabled = busy;
  if (!state) {
    if (!busy) document.querySelector("#status").textContent = "Start a new game to play.";
    return;
  }

  document.querySelector("#status").textContent = state.status;
  document.querySelector("#move-count").textContent = `${state.move_count} ${state.move_count === 1 ? "stone" : "stones"} played`;
  const indicator = document.querySelector("#turn-stone");
  indicator.className = `turn-stone ${state.current_player === 1 ? "black" : "white"}`;
  indicator.hidden = state.done;
  const method = METHODS[selectors[state.current_player].value];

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
    point.disabled = busy || state.done || value !== 0 || method.input !== "human";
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
  const method = METHODS[selectors[state.current_player].value];
  if (method.input === "human") update(method.route, { action: Number(point.dataset.action) });
});

reset.addEventListener("click", () => update("/api/reset", { size: Number(size.value) }));

update("/api/state").then(() => {
  if (state) {
    // Retain a board size set through the API, even if it isn't a preset.
    if (![...size.options].some((option) => Number(option.value) === state.size)) {
      size.add(new Option(`${state.size} × ${state.size}`, state.size));
    }
    size.value = String(state.size);
  }
});
