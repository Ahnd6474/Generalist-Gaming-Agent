// Function BODY, evaluated in the game page by the privileged training environment.
const game = globalThis.tinyRunner;
if (!game) return {state: "loading", value: 0};
return {state: game.ended ? "terminal" : "playing", value: game.score,
        details: {ticks: game.ticks}};
