const queryInput = document.getElementById("query");
const analyzeButton = document.getElementById("analyze");
const modelSelect = document.getElementById("model");
const charCount = document.getElementById("char-count");
const emptyState = document.getElementById("empty-state");
const results = document.getElementById("results");
const errorBox = document.getElementById("error-box");
const resultState = document.getElementById("result-state");

queryInput.addEventListener("input", () => {
  charCount.textContent = queryInput.value.length.toLocaleString() + " / 5,000";
});

document.querySelectorAll(".example").forEach((button) => {
  button.addEventListener("click", () => {
    queryInput.value = button.dataset.query || "";
    queryInput.dispatchEvent(new Event("input"));
    queryInput.focus();
  });
});

function showError(message) {
  emptyState.classList.add("hidden");
  results.classList.add("hidden");
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
  resultState.textContent = "REQUEST FAILED";
}

function renderResult(data) {
  errorBox.classList.add("hidden");
  emptyState.classList.add("hidden");
  results.classList.remove("hidden");
  document.getElementById("domain-name").textContent = data.predicted_domain;
  document.getElementById("confidence").textContent =
    (data.confidence * 100).toFixed(2) + "%";
  document.getElementById("confidence-fill").style.width =
    Math.max(0, Math.min(100, data.confidence * 100)) + "%";
  document.getElementById("query-echo").textContent = data.query;
  document.getElementById("model-used").textContent = data.model.toUpperCase();
  const container = document.getElementById("probabilities");
  container.replaceChildren();
  Object.entries(data.probabilities).forEach(([domain, probability]) => {
    const row = document.createElement("div");
    row.className = "probability" +
      (domain === data.predicted_domain ? " predicted" : "");
    const top = document.createElement("div");
    top.className = "probability-top";
    const name = document.createElement("span");
    name.textContent = domain;
    const value = document.createElement("span");
    value.textContent = (probability * 100).toFixed(2) + "%";
    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("span");
    fill.style.width = Math.max(0, Math.min(100, probability * 100)) + "%";
    top.append(name, value);
    bar.append(fill);
    row.append(top, bar);
    container.append(row);
  });
  resultState.textContent = "PREDICTION COMPLETE";
}

async function analyze() {
  const query = queryInput.value.trim();
  if (!query) {
    showError("Enter a query before starting analysis.");
    queryInput.focus();
    return;
  }
  analyzeButton.disabled = true;
  analyzeButton.querySelector("span").textContent = "Analyzing...";
  resultState.textContent = "RUNNING INFERENCE";
  errorBox.classList.add("hidden");
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, model: modelSelect.value })
    });
    const data = await response.json();
    if (!response.ok || !data.success) {
      throw new Error(data.error || "The prediction request failed.");
    }
    renderResult(data);
  } catch (error) {
    showError(error.message || "Unable to reach the ALDRA server.");
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.querySelector("span").textContent = "Analyze query";
  }
}

analyzeButton.addEventListener("click", analyze);
queryInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    analyze();
  }
});
