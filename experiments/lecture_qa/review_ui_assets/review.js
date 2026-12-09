(() => {
  "use strict";

  const packet = JSON.parse(document.getElementById("review-packet").textContent);
  const VERSION = "lecture-qa-browser-review.v1";
  const METRICS = ["correctness_0_2", "support_0_2", "clarity_0_2", "usefulness_0_2"];
  const FLAGS = ["source_issue", "question_leakage", "semantic_duplicate"];
  const SOURCE_FIELDS = ["suitability", "zero_output_judgment", "notes"];
  const QA_FIELDS = [...METRICS, ...FLAGS, "duplicate_of", "disposition", "notes"];
  const LABELS = {
    correctness_0_2: "Correctness", support_0_2: "Source support",
    clarity_0_2: "Clarity", usefulness_0_2: "Usefulness",
    source_issue: "Source problem", question_leakage: "Answer in question",
    semantic_duplicate: "Duplicate example"
  };
  const SOURCE_LABELS = {
    suitable: "Suitable", needs_context: "Needs more context", unusable: "Unusable"
  };
  const ZERO_OUTPUT_LABELS = {
    appropriate: "Appropriate abstention", missed_opportunity: "Missed opportunity",
    uncertain: "Uncertain"
  };
  const DISPOSITION_LABELS = {accept: "Accept", edit: "Needs an edit", reject: "Reject"};
  const DECISION_BADGES = {accept: "Accepted", edit: "Needs edit", reject: "Rejected"};
  const storageKey = `lecture-qa-review:${packet.identity}`;
  const sourceById = new Map(packet.sources.map(row => [row.source_id, row]));
  const proposalById = new Map(packet.proposals.map(row => [row.proposal_id, row]));
  const items = [];
  packet.sources.forEach(source => {
    const proposals = packet.proposals.filter(row => row.source_id === source.source_id);
    if (proposals.length) proposals.forEach(proposal => items.push({source, proposal}));
    else items.push({source, proposal: null});
  });
  let currentIndex = 0;
  let state = emptyState();
  let sources = new Map();
  let questions = new Map();
  let storageAvailable = true;
  let lastDownloaded = null;
  let draftChanged = false;

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = String(text);
    return node;
  }

  function emptyFields(fields) {
    return Object.fromEntries(fields.map(key => [key, ""]));
  }

  function emptyState() {
    return {
      version: VERSION,
      packet_identity: packet.identity,
      sources: packet.sources.map(row => ({source_id: row.source_id, ...emptyFields(SOURCE_FIELDS)})),
      qa: packet.proposals.map(row => ({proposal_id: row.proposal_id, ...emptyFields(QA_FIELDS)}))
    };
  }

  function refreshMaps() {
    sources = new Map(state.sources.map(row => [row.source_id, row]));
    questions = new Map(state.qa.map(row => [row.proposal_id, row]));
  }

  function exactKeys(value, names) {
    return value !== null && typeof value === "object" && !Array.isArray(value)
      && Object.keys(value).length === names.length
      && names.every(key => Object.prototype.hasOwnProperty.call(value, key));
  }

  function validateRows(rows, originals, idKey, fields, kind) {
    if (!Array.isArray(rows) || rows.length !== originals.size) {
      throw new Error(`${kind} must contain every row in this packet, including unreviewed rows.`);
    }
    const seen = new Set();
    rows.forEach(row => {
      if (!exactKeys(row, [idKey, ...fields]) || typeof row[idKey] !== "string"
          || !originals.has(row[idKey]) || seen.has(row[idKey])) {
        throw new Error(`${kind} contains missing, duplicate, or unknown identifiers or fields.`);
      }
      if (fields.some(key => typeof row[key] !== "string")) {
        throw new Error(`${kind} review values must be strings; use a blank string for unreviewed fields.`);
      }
      seen.add(row[idKey]);
    });
  }

  function sourceFinished(row, original) {
    return Boolean(row.suitability) && (original.status !== "zero_output"
      || Boolean(row.zero_output_judgment));
  }

  function acceptanceIssues(row, sourceReview, proposal) {
    const reasons = [];
    if (!proposal.automatic_valid) reasons.push("This proposal did not pass the automatic checks.");
    if (sourceReview.suitability !== "suitable") reasons.push("Mark the source Suitable after reviewing it.");
    METRICS.forEach(metric => {
      const minimum = packet.rubric.acceptance_minimums[metric];
      if (row[metric] === "" || Number(row[metric]) < minimum) {
        reasons.push(`${LABELS[metric]} needs a score of at least ${minimum} for acceptance.`);
      }
    });
    if (FLAGS.some(flag => row[flag] !== "no")) reasons.push("Review all three issue flags; acceptance requires No for each.");
    if (row.duplicate_of) reasons.push("An accepted example cannot be marked as a duplicate of another.");
    return reasons;
  }

  function decisionIssues(row, sourceReview, proposal) {
    if (row.disposition === "accept") return acceptanceIssues(row, sourceReview, proposal);
    if (["edit", "reject"].includes(row.disposition) && !row.notes.trim()) {
      return ["Add notes explaining the requested edit or rejection."];
    }
    return [];
  }

  function rubricOptions(values, labels) {
    return values.map(value => [value, choiceLabel(labels, value)]);
  }

  function choiceLabel(labels, value) {
    return Object.prototype.hasOwnProperty.call(labels, value) ? labels[value] : value;
  }

  function validateDocument(value, checkDecisions = true) {
    if (!exactKeys(value, ["version", "packet_identity", "sources", "qa"])) {
      throw new Error("This is not a review JSON file with the expected fields.");
    }
    if (value.version !== VERSION || value.packet_identity !== packet.identity) {
      throw new Error("This review file belongs to a different packet or review format. Your current draft was kept.");
    }
    validateRows(value.sources, sourceById, "source_id", SOURCE_FIELDS, "Source review");
    validateRows(value.qa, proposalById, "proposal_id", QA_FIELDS, "QA review");
    const suppliedSources = new Map(value.sources.map(row => [row.source_id, row]));
    value.sources.forEach(row => {
      if (!["", ...packet.rubric.source_suitability].includes(row.suitability)) {
        throw new Error("A source has an unknown suitability judgment.");
      }
      const original = sourceById.get(row.source_id);
      const allowed = original.status === "zero_output"
        ? ["", ...packet.rubric.zero_output_judgments.filter(choice => choice !== "not_applicable")]
        : ["", "not_applicable"];
      if (!allowed.includes(row.zero_output_judgment)) throw new Error("A source has an invalid zero-output judgment.");
    });
    value.qa.forEach(row => {
      if (METRICS.some(metric => !["", "0", "1", "2"].includes(row[metric]))) {
        throw new Error("Each score must be blank, 0, 1, or 2.");
      }
      if (FLAGS.some(flag => !["", "no", "yes"].includes(row[flag]))) {
        throw new Error("Each issue flag must be blank, no, or yes.");
      }
      if (!["", ...packet.rubric.dispositions].includes(row.disposition)) {
        throw new Error("An example has an unknown disposition.");
      }
      if (row.duplicate_of && (!proposalById.has(row.duplicate_of) || row.duplicate_of === row.proposal_id)) {
        throw new Error("A duplicate must identify a different example in this packet.");
      }
      const original = proposalById.get(row.proposal_id);
      if (checkDecisions) {
        const problems = decisionIssues(row, suppliedSources.get(original.source_id), original);
        if (problems.length) throw new Error(`An example's disposition needs attention: ${problems.join(" ")}`);
      }
    });
    return value;
  }

  function fileMessage(message, error = false) {
    const node = document.getElementById("file-message");
    node.hidden = !message;
    node.textContent = message;
    node.className = error ? "notice error" : "notice";
  }

  function storageWarning(message) {
    storageAvailable = false;
    const node = document.getElementById("storage-warning");
    node.hidden = false;
    node.textContent = message + " Download review JSON before leaving this page to keep your work.";
  }

  function saveDraft() {
    draftChanged = true;
    if (storageAvailable) {
      try {
        localStorage.setItem(storageKey, JSON.stringify(state));
      } catch (error) {
        storageWarning("This browser could not save the draft locally.");
      }
    }
    updateStatus();
  }

  function recordChange(record, field, value) {
    record[field] = value;
    saveDraft();
  }

  function selectField(id, label, value, options, onChange, help = "") {
    const group = el("div", "field-group");
    const caption = el("label", "field-label", label);
    caption.htmlFor = id;
    const select = el("select");
    select.id = id;
    options.forEach(([key, text]) => {
      const option = el("option", "", text);
      option.value = key;
      select.append(option);
    });
    select.value = value;
    select.addEventListener("change", () => onChange(select.value));
    group.append(caption, select);
    if (help) group.append(el("p", "field-help", help));
    return group;
  }

  function notesField(id, label, value, onChange, placeholder) {
    const group = el("div", "field-group");
    const caption = el("label", "field-label", label);
    caption.htmlFor = id;
    const textarea = el("textarea");
    textarea.id = id;
    textarea.rows = 2;
    textarea.value = value;
    textarea.placeholder = placeholder;
    textarea.addEventListener("input", () => onChange(textarea.value));
    group.append(caption, textarea);
    return group;
  }

  function currentItem() { return items[currentIndex]; }

  function itemFinished(item) {
    const sourceReview = sources.get(item.source.source_id);
    if (!sourceFinished(sourceReview, item.source)) return false;
    if (!item.proposal) return true;
    const row = questions.get(item.proposal.proposal_id);
    return Boolean(row.disposition) && decisionIssues(row, sourceReview, item.proposal).length === 0;
  }

  function updateStatus() {
    const reviewedSources = packet.sources.filter(row => sourceFinished(sources.get(row.source_id), row)).length;
    const counts = Object.assign(Object.create(null), {accept: 0, edit: 0, reject: 0});
    let reviewed = 0;
    const invalid = [];
    items.forEach((item, index) => {
      if (item.proposal) {
        const row = questions.get(item.proposal.proposal_id);
        const errors = decisionIssues(row, sources.get(item.source.source_id), item.proposal);
        if (errors.length) invalid.push(index + 1);
        if (itemFinished(item)) {
          reviewed += 1;
          counts[row.disposition] = (counts[row.disposition] || 0) + 1;
        }
      }
      const option = document.getElementById("jump-item").options[index];
      if (option) option.textContent = itemLabel(item, index);
    });
    const otherDecisions = reviewed - counts.accept - counts.edit - counts.reject;
    document.getElementById("review-summary").textContent = packet.proposals.length
      ? `${reviewed} / ${packet.proposals.length} Q&A reviewed · ${counts.accept} accepted · ${counts.edit} to edit · ${counts.reject} rejected${otherDecisions ? ` · ${otherDecisions} other decisions` : ""}`
      : `${reviewedSources} / ${packet.sources.length} sources reviewed · No Q&A proposals in this packet`;
    const progress = document.getElementById("review-progress");
    progress.max = packet.proposals.length || packet.sources.length || 1;
    progress.value = packet.proposals.length ? reviewed : reviewedSources;
    document.getElementById("source-summary").textContent = `${reviewedSources} / ${packet.sources.length} sources assessed`;
    document.getElementById("draft-status").textContent = storageAvailable
      ? (draftChanged ? "Draft saved in this browser" : "Browser draft ready")
      : "Draft is only in this open page";
    const download = document.getElementById("download-review");
    download.disabled = invalid.length > 0;
    const exportStatus = document.getElementById("export-status");
    if (invalid.length) {
      exportStatus.textContent = `Fix disposition requirements for item${invalid.length > 1 ? "s" : ""} ${invalid.slice(0, 4).join(", ")}${invalid.length > 4 ? "…" : ""} before downloading.`;
    } else if (lastDownloaded === JSON.stringify(state)) {
      exportStatus.textContent = "This draft matches the last downloaded review file.";
    } else {
      exportStatus.textContent = draftChanged ? "Download a review file to preserve these judgments." : "A partial review can be saved; blank fields stay pending.";
    }
    document.getElementById("previous-item").disabled = currentIndex === 0;
    document.getElementById("next-item").disabled = currentIndex >= items.length - 1;
    document.getElementById("next-unreviewed").disabled = !items.some(item => !itemFinished(item));
    const item = currentItem();
    if (!item || !item.proposal) return;
    const row = questions.get(item.proposal.proposal_id);
    const sourceReview = sources.get(item.source.source_id);
    METRICS.forEach(metric => {
      const target = document.getElementById(`anchor-${metric}`);
      if (target) target.textContent = row[metric] === ""
        ? "Not scored yet. Choose 0, 1, or 2 after reviewing the answer."
        : packet.rubric.score_anchors[metric][row[metric]];
    });
    const badge = document.getElementById("disposition-badge");
    if (badge) {
      const invalidDecision = decisionIssues(row, sourceReview, item.proposal).length > 0;
      badge.textContent = invalidDecision ? "Decision needs attention" : row.disposition
        ? choiceLabel(DECISION_BADGES, row.disposition) : "Unreviewed";
      const badgeClass = ["accept", "edit", "reject"].includes(row.disposition) ? row.disposition : "";
      badge.className = `badge ${invalidDecision ? "edit" : badgeClass}`;
    }
    const accept = document.getElementById("accept-next");
    const acceptanceAllowed = packet.rubric.dispositions.includes("accept");
    if (accept) {
      accept.hidden = !acceptanceAllowed;
      accept.disabled = !acceptanceAllowed || acceptanceIssues(row, sourceReview, item.proposal).length > 0;
    }
    const disposition = document.getElementById("qa-disposition");
    if (disposition) {
      const option = Array.from(disposition.options).find(entry => entry.value === "accept");
      if (option) option.disabled = acceptanceIssues(row, sourceReview, item.proposal).length > 0;
    }
    const validation = document.getElementById("decision-validation");
    if (!validation) return;
    validation.replaceChildren();
    const actualErrors = decisionIssues(row, sourceReview, item.proposal);
    if (actualErrors.length) {
      validation.className = "validation-status error";
      const list = el("ul");
      actualErrors.forEach(error => list.append(el("li", "", error)));
      validation.append(el("strong", "", "Complete this decision before exporting:"), list);
    } else if (row.disposition) {
      validation.className = "validation-status ready";
      validation.textContent = itemFinished(item)
        ? "This review decision is ready to export."
        : "Decision saved. Assess the source to finish reviewing this item.";
    } else {
      validation.className = "validation-status";
      const needed = acceptanceIssues(row, sourceReview, item.proposal);
      validation.textContent = !acceptanceAllowed
        ? "Review the source and scores, then choose one of the dispositions available in this rubric."
        : needed.length
        ? "Review the source, four scores, and issue flags before accepting. Edit or reject with explanatory notes."
        : "All acceptance requirements are met. Choose a disposition to finish this review.";
    }
  }

  function itemLabel(item, index) {
    const row = item.proposal ? questions.get(item.proposal.proposal_id) : null;
    const status = itemFinished(item) ? (row ? row.disposition : "reviewed") : "pending";
    const detail = item.proposal ? item.proposal.question : "Source-only review";
    return `${index + 1}. [${status}] ${item.source.title || "Untitled"} — ${String(detail).slice(0, 95)}`;
  }

  function renderSource(source) {
    const panel = document.getElementById("source-panel");
    panel.replaceChildren();
    const row = sources.get(source.source_id);
    const heading = el("div", "section-heading");
    heading.append(el("p", "section-kicker", "Source passage"), el("span", "badge", source.status || "unknown"));
    panel.append(heading, el("h2", "source-title", source.title || "Untitled source"));
    if (source.source_url) {
      try {
        const url = new URL(source.source_url);
        if (["http:", "https:"].includes(url.protocol) && url.hostname && !url.username) {
          const paragraph = el("p", "source-link");
          const link = el("a", "", "Open Wikipedia article ↗");
          link.href = url.href;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          paragraph.append(link);
          panel.append(paragraph);
        }
      } catch (error) { /* Malformed source URLs are displayed only as provenance text. */ }
    }
    const passage = el("div", "source-text passage-scroll", source.text || "No source text was provided.");
    passage.id = "source-text";
    passage.tabIndex = 0;
    passage.setAttribute("aria-label", "Full supplied passage");
    panel.append(passage);
    const review = el("div", "source-review");
    review.append(selectField("source-suitability", "Is this passage suitable?", row.suitability,
      [["", "Not assessed"], ...rubricOptions(packet.rubric.source_suitability, SOURCE_LABELS)],
      value => recordChange(row, "suitability", value), "This source judgment is shared by its Q&A examples."));
    if (source.status === "zero_output") {
      review.append(selectField("source-zero-output", "Was returning no examples appropriate?", row.zero_output_judgment,
        [["", "Not assessed"], ...rubricOptions(packet.rubric.zero_output_judgments
          .filter(value => value !== "not_applicable"), ZERO_OUTPUT_LABELS)],
        value => recordChange(row, "zero_output_judgment", value)));
    }
    review.append(notesField("source-notes", "Source notes", row.notes,
      value => recordChange(row, "notes", value), "Missing context, weak evidence, or other source observations…"));
    panel.append(review);
    const details = el("details", "source-details");
    details.append(el("summary", "", "Source details"));
    details.append(el("pre", "", `Source ID: ${source.source_id}`));
    if (source.automatic_errors && source.automatic_errors.length) details.append(el("pre", "", JSON.stringify(source.automatic_errors, null, 2)));
    if (source.provider_diagnostic) details.append(el("pre", "", JSON.stringify(source.provider_diagnostic, null, 2)));
    if (source.raw_output_text) details.append(el("pre", "", source.raw_output_text));
    panel.append(details);
  }

  function scoreControl(metric, row) {
    const fieldset = el("fieldset", "score-row");
    fieldset.append(el("legend", "", LABELS[metric]));
    const options = el("div", "score-options");
    ["", "0", "1", "2"].forEach(value => {
      const label = el("label", "score-choice");
      const input = el("input");
      input.type = "radio";
      input.name = metric;
      input.id = `score-${metric}-${value || "blank"}`;
      input.value = value;
      input.checked = row[metric] === value;
      const description = value === "" ? "Not scored" : packet.rubric.score_anchors[metric][value];
      input.setAttribute("aria-label", `${LABELS[metric]}: ${value === "" ? "not scored" : `${value} — ${description}`}`);
      input.setAttribute("aria-describedby", `anchor-${metric}`);
      label.title = description;
      input.addEventListener("change", () => recordChange(row, metric, value));
      label.append(input, el("span", "", value === "" ? "Not scored" : value));
      options.append(label);
    });
    const description = el("p", "score-description");
    description.id = `anchor-${metric}`;
    description.setAttribute("aria-live", "polite");
    fieldset.append(options, description);
    return fieldset;
  }

  function renderQuestion(item) {
    const panel = document.getElementById("question-panel");
    panel.replaceChildren();
    const proposal = item.proposal;
    if (!proposal) {
      panel.append(el("p", "section-kicker", `Item ${currentIndex + 1} of ${items.length}`));
      panel.append(el("h2", "question-title", "No Q&A proposals for this source"));
      panel.append(el("p", "empty-proposals", item.source.status === "zero_output"
        ? "The teacher completed this request without proposing an example. Review the source and record whether this abstention was appropriate."
        : "This source has no saved proposals to score. Its status and any provider details are preserved in the source panel."));
      return;
    }
    const row = questions.get(proposal.proposal_id);
    const heading = el("div", "section-heading");
    const badge = el("span", "badge");
    badge.id = "disposition-badge";
    heading.append(el("p", "section-kicker", `Item ${currentIndex + 1} of ${items.length} · ${proposal.category || "Q&A"}`), badge);
    panel.append(heading, el("h2", "question-title", proposal.question));
    const answer = el("div", "answer-block");
    answer.append(el("h3", "", "Proposed answer"), el("p", "source-text", proposal.answer));
    panel.append(answer);
    const evidence = el("details", "evidence-details");
    evidence.open = true;
    evidence.append(el("summary", "", "Supplied evidence quotes"));
    const quotes = Array.isArray(proposal.evidence_quotes) ? proposal.evidence_quotes : [proposal.evidence_quotes];
    quotes.forEach(quote => evidence.append(el("blockquote", "", typeof quote === "string" ? quote : JSON.stringify(quote))));
    if (!quotes.length) evidence.append(el("p", "field-help", "No evidence quotes were supplied."));
    panel.append(evidence);
    if (!proposal.automatic_valid) {
      const warning = el("div", "notice error", "This proposal failed automatic checks and cannot be accepted unchanged.");
      warning.append(el("pre", "", JSON.stringify(proposal.automatic_errors || [], null, 2)));
      panel.append(warning);
    }
    const scoring = el("section", "scoring-section");
    scoring.append(el("h3", "", "Evaluate this example"));
    METRICS.forEach(metric => scoring.append(scoreControl(metric, row)));
    const flagHeader = el("div", "flags-header");
    const noIssues = el("button", "button secondary small", "No issues found");
    noIssues.type = "button";
    noIssues.id = "no-issues";
    noIssues.title = "Explicitly mark all three issue flags No for this example.";
    noIssues.addEventListener("click", () => {
      FLAGS.forEach(flag => {
        row[flag] = "no";
        document.getElementById(`qa-${flag}`).value = "no";
      });
      saveDraft();
    });
    flagHeader.append(el("h3", "", "Issue flags"), noIssues);
    scoring.append(flagHeader);
    const flagGrid = el("div", "flags-grid");
    FLAGS.forEach(flag => flagGrid.append(selectField(`qa-${flag}`, LABELS[flag], row[flag], [
      ["", "Not checked"], ["no", "No"], ["yes", "Yes"]
    ], value => recordChange(row, flag, value))));
    scoring.append(flagGrid);
    const dispositionGrid = el("div", "disposition-grid");
    dispositionGrid.append(selectField("qa-disposition", "Your decision", row.disposition,
      [["", "Not decided"], ...rubricOptions(packet.rubric.dispositions, DISPOSITION_LABELS)],
      value => recordChange(row, "disposition", value)));
    const duplicates = [["", "No duplicate identified"], ...packet.proposals
      .filter(other => other.proposal_id !== proposal.proposal_id)
      .map(other => [other.proposal_id, String(other.question).slice(0, 100)])];
    dispositionGrid.append(selectField("qa-duplicate_of", "Duplicate of", row.duplicate_of, duplicates,
      value => recordChange(row, "duplicate_of", value)));
    scoring.append(dispositionGrid);
    scoring.append(notesField("qa-notes", "Review notes", row.notes,
      value => recordChange(row, "notes", value), "Explain any edit or rejection; record uncertainty or a useful observation…"));
    const validation = el("div", "validation-status");
    validation.id = "decision-validation";
    validation.setAttribute("aria-live", "polite");
    scoring.append(validation);
    const actions = el("div", "review-action-row");
    const acceptNext = el("button", "button primary", "Accept & next →");
    acceptNext.type = "button";
    acceptNext.id = "accept-next";
    acceptNext.addEventListener("click", () => {
      if (!packet.rubric.dispositions.includes("accept")
          || acceptanceIssues(row, sources.get(item.source.source_id), proposal).length) return;
      row.disposition = "accept";
      document.getElementById("qa-disposition").value = "accept";
      saveDraft();
      if (currentIndex < items.length - 1) showItem(currentIndex + 1, true);
      else nextUnreviewed();
    });
    actions.append(el("p", "", "Each score and flag is your judgment. Nothing is accepted by default."), acceptNext);
    scoring.append(actions);
    panel.append(scoring);
    const details = el("details", "source-details");
    details.append(el("summary", "", "Example identifier"), el("pre", "", proposal.proposal_id));
    panel.append(details);
  }

  function showItem(index, scroll = false) {
    if (index < 0 || index >= items.length) return;
    currentIndex = index;
    document.getElementById("jump-item").value = String(index);
    renderSource(items[index].source);
    renderQuestion(items[index]);
    updateStatus();
    if (scroll) {
      const panel = document.getElementById("question-panel");
      panel.tabIndex = -1;
      panel.focus({preventScroll: true});
      document.querySelector(".review-navigation").scrollIntoView({block: "start"});
    }
  }

  function nextUnreviewed() {
    for (let offset = 1; offset <= items.length; offset += 1) {
      const index = (currentIndex + offset) % items.length;
      if (!itemFinished(items[index])) {
        showItem(index, true);
        return;
      }
    }
    fileMessage("Every review item has a decision. Download review JSON to keep the completed review.");
  }

  function renderRubric() {
    const target = document.getElementById("rubric-details");
    target.className = "rubric-grid";
    METRICS.forEach(metric => {
      const section = el("section");
      section.append(el("h3", "", LABELS[metric]));
      const list = el("ul");
      ["0", "1", "2"].forEach(value => list.append(el("li", "", `${value}: ${packet.rubric.score_anchors[metric][value]}`)));
      section.append(list);
      target.append(section);
    });
  }

  try {
    const saved = localStorage.getItem(storageKey);
    if (saved) {
      state = validateDocument(JSON.parse(saved), false);
      draftChanged = true;
      fileMessage("Restored your draft for this review packet from this browser.");
    }
  } catch (error) {
    if (error instanceof SyntaxError || error.message.includes("review") || error.message.includes("packet")) {
      fileMessage("The saved browser draft could not be loaded. It was left in storage; use a valid downloaded review file to restore your work.", true);
      // Avoid silently replacing an unreadable saved draft with an empty one.
      storageWarning("Automatic draft saving is paused because the stored draft could not be validated.");
    } else {
      storageWarning("Local browser storage is unavailable.");
    }
  }
  refreshMaps();
  document.getElementById("scope").textContent = packet.scope || packet.rubric.purpose || "Review the supplied examples.";
  document.getElementById("packet-label").textContent = `Packet ${packet.identity.slice(0, 12)} · ${packet.proposals.length} Q&A · ${packet.sources.length} sources`;
  const jump = document.getElementById("jump-item");
  items.forEach((item, index) => {
    const option = el("option", "", itemLabel(item, index));
    option.value = String(index);
    jump.append(option);
  });
  jump.addEventListener("change", () => showItem(Number(jump.value), true));
  document.getElementById("previous-item").addEventListener("click", () => showItem(currentIndex - 1, true));
  document.getElementById("next-item").addEventListener("click", () => showItem(currentIndex + 1, true));
  document.getElementById("next-unreviewed").addEventListener("click", nextUnreviewed);
  document.getElementById("download-review").addEventListener("click", () => {
    try {
      validateDocument(state);
      const contents = JSON.stringify(state, null, 2) + "\n";
      const blob = new Blob([contents], {type: "application/json;charset=utf-8"});
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `qa-review-${packet.identity.slice(0, 12)}.json`;
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
      lastDownloaded = JSON.stringify(state);
      fileMessage("Download started on this computer. Keep the JSON file for CSV import, or load it here to continue reviewing.");
      updateStatus();
    } catch (error) {
      fileMessage(`The review file could not be downloaded: ${error.message}`, true);
    }
  });
  const fileInput = document.getElementById("review-file");
  document.getElementById("load-review").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", async () => {
    const file = fileInput.files && fileInput.files[0];
    if (!file) return;
    try {
      const loaded = validateDocument(JSON.parse(await file.text()));
      const changed = JSON.stringify(loaded) !== JSON.stringify(state);
      const hasJudgments = state.sources.some(row => SOURCE_FIELDS.some(key => row[key]))
        || state.qa.some(row => QA_FIELDS.some(key => row[key]));
      if (changed && hasJudgments && !window.confirm("Replace the current browser draft with this review file? Download the current draft first if you want to keep both.")) return;
      state = loaded;
      refreshMaps();
      saveDraft();
      lastDownloaded = JSON.stringify(state);
      showItem(currentIndex);
      fileMessage("Loaded the review file for this packet. You can continue scoring and download an updated copy.");
    } catch (error) {
      fileMessage(`The review file was not loaded: ${error.message}`, true);
    } finally {
      fileInput.value = "";
    }
  });
  window.addEventListener("beforeunload", event => {
    if (!storageAvailable && draftChanged && lastDownloaded !== JSON.stringify(state)) {
      event.preventDefault();
      event.returnValue = "";
    }
  });
  renderRubric();
  document.getElementById("workspace").hidden = false;
  document.getElementById("file-actions").hidden = false;
  document.getElementById("fallback").hidden = true;
  if (items.length) showItem(0);
  else {
    document.getElementById("question-panel").append(el("p", "empty-proposals", "This review packet contains no sources or proposals."));
    updateStatus();
  }
})();
