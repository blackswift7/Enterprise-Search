"use strict";

const EXAMPLES = [
  "How long do contractor accounts last before they expire?",
  "How long are nightly backups kept, and who must approve a restore to production?",
  "What is the default wait time, and how does it differ between hosted and dedicated tiers?",
  "How long did the INC-2087 outage last?",
  "What is the parental leave policy?",
];
const $ = id => document.getElementById(id);
const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

function sourceCard(citation) {
  const card = el("div", "card source");
  const body = el("div", "card-body p-4");
  body.append(el("h2", "h5 mb-3 text-break-anywhere", citation.title));
  // Python offsets count characters, so split by character instead of UTF-16 unit.
  const text = [...citation.passage];
  const passage = el("p", "passage text-break-anywhere");
  passage.append(text.slice(0, citation.start).join(""), el("mark", "", citation.quote), text.slice(citation.end).join(""));
  const facts = el("dl", "row small mb-0 pt-3 border-top");
  for (const [name, value] of [["Source", citation.source_type], ["Document ID", citation.doc_id], ["Passage", citation.ordinal]]) {
    facts.append(el("dt", "col-4 col-sm-3 fw-normal text-body-secondary", name), el("dd", "col-8 col-sm-9 mb-1 text-break-anywhere", value));
  }
  body.append(passage, facts);
  card.append(body);
  return card;
}

function showAnswer(data) {
  const row = el("div", "row g-3 align-items-start");
  const answers = el("div", "col-lg-5");
  const source = el("div", "col-lg-7");
  const list = el("div", "card");
  const buttons = [];
  const open = (index, reveal) => {
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", i === index));
    source.replaceChildren(sourceCard(data.citations[index]));
    // On small screens the source sits below the answers, so bring it into view.
    if (reveal) source.scrollIntoView({ block: "nearest" });
  };
  const parts = data.parts ?? [{ answer: data.answer, citation: 1 }];
  parts.forEach((part, position) => {
    const index = part.citation - 1;
    const fact = el("div", position ? "p-4 border-top" : "p-4");
    if (part.question) fact.append(el("h2", "h6 fw-normal text-body-secondary mb-1", part.question[0].toUpperCase() + part.question.slice(1)));
    fact.append(el("p", "answer text-break-anywhere mb-3", part.answer));
    const button = el("button", "btn btn-sm btn-quiet cite", `Source: ${data.citations[index].title}`);
    button.type = "button";
    button.onclick = () => open(index, true);
    buttons[index] = button;
    fact.append(button);
    list.append(fact);
  });
  answers.append(list);
  row.append(answers, source);
  $("result").replaceChildren(row);
  open(0, false);
  const time = data.elapsed_ms < 100 ? "under 0.1 s" : `${(data.elapsed_ms / 1000).toFixed(1)} s`;
  $("status").textContent = `${parts.length === 1 ? "Answer" : `${parts.length} answers`} found in ${time}`;
}

function showNoEvidence(documents) {
  const card = el("div", "card");
  const body = el("div", "card-body p-4");
  body.append(el("h2", "h4", "Not enough evidence to answer"),
    el("p", "text-body-secondary mb-0", "The documents may not cover this, or part of the question could not be confirmed. Try naming the policy, system or incident."));
  if (documents.length) {
    body.append(el("h3", "h6 mt-4 mb-2", "Closest documents"));
    for (const hit of documents) {
      const item = el("details", "border-top py-3");
      item.append(el("summary", "fw-semibold", hit.title), el("p", "passage text-break-anywhere mt-2 mb-0", hit.passage));
      body.append(item);
    }
  }
  card.append(body);
  $("result").replaceChildren(card);
  $("status").textContent = "No supported answer";
}

function showFailure(text) {
  const alert = el("div", "alert alert-danger mb-0");
  alert.append(el("h2", "h5", "Search is unavailable"), el("p", "mb-0", text));
  $("result").replaceChildren(alert);
  $("status").textContent = "Search failed";
}

function questionError(text) {
  $("question-error").textContent = text;
  $("question").classList.toggle("is-invalid", Boolean(text));
  $("question").setAttribute("aria-invalid", Boolean(text));
  if (text) $("question").focus();
}

function setBusy(busy) {
  $("submit").disabled = busy;
  $("submit").textContent = busy ? "Searching…" : "Search";
  $("result").setAttribute("aria-busy", busy);
  if (busy) $("status").textContent = "Searching the documents…";
}

async function ask(question) {
  if ($("submit").disabled) return;
  if (!question.trim()) return questionError("Enter a question.");
  questionError("");
  setBusy(true);
  try {
    const response = await fetch("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }),
    });
    const data = await response.json();
    if (response.status === 400) {
      $("status").textContent = "";
      questionError(data.error);
    } else if (!response.ok) showFailure(`${data.error} Check the server window, then try again.`);
    else if (data.status === "answered") showAnswer(data);
    else showNoEvidence(data.closest_documents);
  } catch {
    showFailure("The server did not respond. Check that it is still running, then try again.");
  } finally {
    setBusy(false);
  }
}

$("form").addEventListener("submit", event => { event.preventDefault(); ask($("question").value); });
for (const example of EXAMPLES) {
  const button = el("button", "btn btn-sm btn-quiet example", example);
  button.type = "button";
  button.onclick = () => { $("question").value = example; ask(example); };
  $("example-list").append(button);
}
fetch("/api/status").then(response => response.json()).then(status => {
  if (!status.documents) return;
  $("index").textContent = `Searches ${status.documents.toLocaleString("en")} documents`;
  // The example questions only match the bundled synthetic documents.
  $("examples").hidden = status.index !== "demo.sqlite";
}).catch(() => {});
