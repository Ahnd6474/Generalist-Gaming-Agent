// SPDX-License-Identifier: MIT
// Standalone import fixture: ArrowRight collects 20 points, then the episode ends.
globalThis.tinyRunner = {score: 0, ended: false, ticks: 0};
const canvas = document.getElementById("game");
const context = canvas.getContext("2d");
const keys = new Set();
addEventListener("keydown", event => { keys.add(event.key); event.preventDefault(); });
addEventListener("keyup", event => { keys.delete(event.key); event.preventDefault(); });
function tick() {
  const game = globalThis.tinyRunner;
  game.ticks++;
  if (!game.ended && keys.has("ArrowRight")) game.score++;
  game.ended = game.score >= 20;
  context.fillStyle = "#112233";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "#4ade80";
  context.fillRect(10 + game.score * 10, 110, 20, 20);
  context.fillStyle = "white";
  context.font = "18px sans-serif";
  context.fillText(game.ended ? "Finished" : "Hold ArrowRight", 12, 30);
  context.fillText("Score: " + game.score, 12, 60);
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
