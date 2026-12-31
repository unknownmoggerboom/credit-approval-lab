const workbench = document.querySelector("#workbench");
const presets = JSON.parse(workbench.dataset.presets);
const form = document.querySelector("#profile");
const controls = [...form.querySelectorAll("input, select")];
const presetButtons = [...document.querySelectorAll(".preset")];
const status = document.querySelector("#form-status");
const cutoff = document.querySelector("#cutoff");
const run = form.querySelector('button[type="submit"]');
let profileRevision = 0;
let result = JSON.parse(workbench.dataset.initial);

function showDecision() {
  const threshold = Number(cutoff.value) / 100;
  document.querySelector("#cutoff-value").textContent = `${cutoff.value}%`;
  const outcome = document.querySelector("#outcome");
  const approved = result.probability >= threshold;
  outcome.textContent = approved ? "Simulated approval" : "Simulated rejection";
  outcome.dataset.approved = String(approved);
}

function showResult() {
  document.querySelector("#score").textContent =
    `${(result.probability * 100).toFixed(1)}%`;
  document.querySelector("#gauge").value = result.probability;
  const rows = result.contributions.slice(0, 4).map(({field, log_odds}) => {
    const row = document.createElement("li");
    const label = document.createElement("span");
    const value = document.createElement("strong");
    label.textContent = field;
    value.textContent = `${log_odds >= 0 ? "+" : "−"}${Math.abs(log_odds).toFixed(2)}`;
    value.dataset.positive = String(log_odds >= 0);
    row.append(label, value);
    return row;
  });
  document.querySelector("#factors").replaceChildren(...rows);
  document.querySelector("#imputed").textContent = result.missing.length
    ? `Filled by model: ${result.missing.join(", ")}`
    : "All 15 inputs supplied.";
  showDecision();
}

function loadProfile(values, name) {
  profileRevision += 1;
  controls.forEach(control => {
    control.value = values[control.name] ?? "";
  });
  presetButtons.forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.preset === name));
  });
}

for (const button of presetButtons) {
  button.addEventListener("click", () => {
    loadProfile(presets[button.dataset.preset], button.dataset.preset);
    status.textContent = "Example loaded. Score profile to update the readout.";
  });
}

form.addEventListener("input", () => {
  profileRevision += 1;
  presetButtons.forEach(button => button.setAttribute("aria-pressed", "false"));
  status.textContent = "Inputs changed. Score profile to update the readout.";
});

document.querySelector("#clear").addEventListener("click", () => {
  loadProfile({});
  status.textContent = "Inputs cleared. Enter one or more fields to score.";
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (run.disabled) return;
  const submittedRevision = profileRevision;
  const record = Object.fromEntries(controls.map(control => [
    control.name,
    control.value === "" ? null : control.type === "number" ? control.valueAsNumber : control.value,
  ]));
  run.disabled = true;
  status.textContent = "Scoring profile…";
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(record),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "The model could not score this profile.");
    if (profileRevision !== submittedRevision) return;
    result = payload;
    showResult();
    status.textContent = `Profile scored. Estimated historical approval: ${document.querySelector("#score").textContent}.`;
  } catch (error) {
    if (profileRevision === submittedRevision) status.textContent = error.message;
  } finally {
    run.disabled = false;
  }
});

cutoff.addEventListener("input", showDecision);
document.querySelector("#reset-cutoff").addEventListener("click", () => {
  cutoff.value = String(Math.round(result.cutoff * 100));
  showDecision();
});

const first = presetButtons[0].dataset.preset;
loadProfile(presets[first], first);
showResult();
