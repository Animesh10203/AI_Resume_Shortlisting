import { useEffect, useMemo, useRef, useState } from "react";
import mammoth from "mammoth";
import { cn } from "@/utils/cn";
import {
  buildTfidfVectors,
  cleanAlpha,
  cosineSimilarityNormalized,
  topContributingTerms,
  type TfidfVector,
} from "@/utils/tfidf";

// pdfjs-dist setup (worker via CDN to keep this build simple)
import * as pdfjsLib from "pdfjs-dist";
pdfjsLib.GlobalWorkerOptions.workerSrc =
  "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.worker.min.mjs";

type ParsedResume = {
  id: string;
  name: string;
  file: File;
  ext: "pdf" | "docx" | "doc" | "txt" | "unknown";
  text: string; // extracted text for preview
  cleanedText: string; // cleaned for TF-IDF scoring
  wordCount: number;
  score: number; // 0..100
  status: "Shortlisted" | "Rejected";
  explain: { term: string; contribution: number }[];
};

type SortKey = "score" | "name" | "words";

type ParsedCorpus = {
  jobClean: string;
  resumeCleans: string[];
  jobVec: TfidfVector;
  resumeVecs: TfidfVector[];
};

function extOf(name: string): ParsedResume["ext"] {
  const m = name.toLowerCase().match(/\.([a-z0-9]+)$/);
  const ext = (m?.[1] ?? "unknown") as ParsedResume["ext"];
  if (ext === "pdf" || ext === "docx" || ext === "doc" || ext === "txt") return ext;
  return "unknown";
}

function normalizeText(s: string) {
  return s
    .replace(/\u00A0/g, " ")
    .replace(/[\r\n\t]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

async function readTextFile(file: File) {
  return normalizeText(await file.text());
}

async function parsePdf(file: File) {
  const buf = await file.arrayBuffer();
  const pdf = await pdfjsLib.getDocument({ data: buf }).promise;
  let out = "";
  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();
    const strings = (content.items as unknown[])
      .map((it) => {
        if (it && typeof it === "object" && "str" in it) {
          const s = (it as { str?: unknown }).str;
          return typeof s === "string" ? s : "";
        }
        return "";
      })
      .filter(Boolean);
    out += strings.join(" ") + "\n";
  }
  return normalizeText(out);
}

async function parseDocx(file: File) {
  const buf = await file.arrayBuffer();
  const res = await mammoth.extractRawText({ arrayBuffer: buf });
  return normalizeText(res.value ?? "");
}

function bytesToSize(bytes: number) {
  const units = ["B", "KB", "MB", "GB"];
  let b = bytes;
  let i = 0;
  while (b >= 1024 && i < units.length - 1) {
    b /= 1024;
    i++;
  }
  return `${b.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}

function safeUrlFor(file: File) {
  return URL.createObjectURL(file);
}

function formatExtBadge(ext: ParsedResume["ext"]) {
  switch (ext) {
    case "pdf":
      return "PDF";
    case "docx":
      return "DOCX";
    case "doc":
      return "DOC";
    case "txt":
      return "TXT";
    default:
      return "FILE";
  }
}

function uniqueTermCount(cleaned: string) {
  if (!cleaned.trim()) return 0;
  const terms = cleaned.split(" ").map((t) => t.trim()).filter(Boolean);
  return new Set(terms).size;
}

async function parseResumeFile(file: File): Promise<{ text: string; ext: ParsedResume["ext"] }> {
  const ext = extOf(file.name);
  try {
    if (ext === "pdf") return { text: await parsePdf(file), ext };
    if (ext === "docx") return { text: await parseDocx(file), ext };
    if (ext === "txt") return { text: await readTextFile(file), ext };
    // .doc (legacy) is not reliably parsable in-browser without server-side conversion.
    if (ext === "doc") {
      return { text: normalizeText(await file.text().catch(() => "")), ext };
    }
    return { text: normalizeText(await file.text().catch(() => "")), ext: "unknown" };
  } catch {
    return { text: "", ext };
  }
}

function buildCorpus(jobText: string, resumeCleans: string[]): ParsedCorpus {
  const jobClean = cleanAlpha(jobText);
  const docs = [jobClean, ...resumeCleans];
  const { vectors } = buildTfidfVectors(docs);
  const jobVec = vectors[0] ?? new Map();
  const resumeVecs = vectors.slice(1);
  return { jobClean, resumeCleans, jobVec, resumeVecs };
}

export function App() {
  const [reqFile, setReqFile] = useState<File | null>(null);
  const [reqText, setReqText] = useState<string>("");
  const [resumes, setResumes] = useState<File[]>([]);

  const [parsing, setParsing] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number }>({ done: 0, total: 0 });
  const [error, setError] = useState<string | null>(null);

  const [results, setResults] = useState<ParsedResume[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const [sortKey, setSortKey] = useState<SortKey>("score");
  const [sortDir, setSortDir] = useState<"desc" | "asc">("desc");
  const [minScore, setMinScore] = useState(0);
  const [threshold, setThreshold] = useState(50);

  const previewRef = useRef<HTMLDivElement | null>(null);

  const selected = useMemo(() => results.find((r) => r.id === selectedId) ?? null, [results, selectedId]);

  const filteredSorted = useMemo(() => {
    const filtered = results.filter((r) => r.score >= minScore);
    const dir = sortDir === "desc" ? -1 : 1;
    const sorted = [...filtered].sort((a, b) => {
      if (sortKey === "score") return (a.score - b.score) * dir;
      if (sortKey === "words") return (a.wordCount - b.wordCount) * dir;
      return a.name.localeCompare(b.name) * dir;
    });
    return sorted;
  }, [results, minScore, sortKey, sortDir]);

  useEffect(() => {
    if (!selectedId && filteredSorted.length) setSelectedId(filteredSorted[0].id);
    if (selectedId && !filteredSorted.some((r) => r.id === selectedId)) {
      setSelectedId(filteredSorted[0]?.id ?? null);
    }
  }, [filteredSorted, selectedId]);

  useEffect(() => {
    if (selected && previewRef.current) previewRef.current.scrollTop = 0;
  }, [selectedId, selected]);

  const reqClean = useMemo(() => cleanAlpha(reqText), [reqText]);
  const reqStats = useMemo(() => {
    const terms = uniqueTermCount(reqClean);
    return reqText.trim() ? `${terms} unique term(s) after cleaning` : "Add a requirements .txt or paste requirements below.";
  }, [reqText, reqClean]);

  async function onPickRequirements(file: File | null) {
    setError(null);
    setReqFile(file);
    if (!file) {
      setReqText("");
      return;
    }
    try {
      const txt = await readTextFile(file);
      setReqText(txt);
    } catch {
      setError("Could not read requirements file.");
    }
  }

  function openSelected() {
    if (!selected) return;
    const url = safeUrlFor(selected.file);
    window.open(url, "_blank", "noopener,noreferrer");
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
  }

  async function runShortlist() {
    setError(null);
    setParsing(true);
    setResults([]);
    setSelectedId(null);

    const total = resumes.length;
    setProgress({ done: 0, total });

    if (!reqText.trim()) {
      setParsing(false);
      setError("Add a requirements .txt first (or paste requirements). A match score needs something to match against.");
      return;
    }

    if (total === 0) {
      setParsing(false);
      setError("Add at least one resume file (.pdf/.docx).");
      return;
    }

    // 1) Parse all resumes (text extraction)
    const parsed: Omit<ParsedResume, "score" | "status" | "explain">[] = [];
    for (let i = 0; i < resumes.length; i++) {
      const file = resumes[i]!;
      const { text, ext } = await parseResumeFile(file);
      const wordCount = text ? text.split(/\s+/).filter(Boolean).length : 0;
      parsed.push({
        id: `${file.name}-${file.size}-${file.lastModified}`,
        name: file.name,
        file,
        ext,
        text,
        cleanedText: cleanAlpha(text),
        wordCount,
      });
      setProgress({ done: i + 1, total });
    }

    // 2) TF-IDF + cosine similarity (mirrors your Python approach)
    const corpus = buildCorpus(reqText, parsed.map((p) => p.cleanedText));

    const computed: ParsedResume[] = parsed.map((p, idx) => {
      const rVec = corpus.resumeVecs[idx] ?? new Map();
      const sim = cosineSimilarityNormalized(corpus.jobVec, rVec); // 0..1
      const score = Math.round(sim * 10000) / 100; // keep 2 decimals like Python
      const status: ParsedResume["status"] = score >= threshold ? "Shortlisted" : "Rejected";
      const explain = topContributingTerms(corpus.jobVec, rVec, 30);
      return { ...p, score, status, explain };
    });

    setResults(computed);
    setParsing(false);
  }

  function resetAll() {
    setError(null);
    setReqFile(null);
    setReqText("");
    setResumes([]);
    setResults([]);
    setSelectedId(null);
    setMinScore(0);
    setThreshold(50);
    setSortKey("score");
    setSortDir("desc");
    setProgress({ done: 0, total: 0 });
  }

  // Update status when threshold changes (without re-parsing)
  useEffect(() => {
    if (results.length === 0) return;
    setResults((prev) =>
      prev.map((r) => ({
        ...r,
        status: r.score >= threshold ? "Shortlisted" : "Rejected",
      }))
    );
  }, [threshold]);

  return (
    <div className="min-h-screen bg-[radial-gradient(1200px_800px_at_20%_10%,rgba(255,255,255,0.08),transparent_60%),radial-gradient(900px_600px_at_80%_0%,rgba(255,255,255,0.06),transparent_55%),linear-gradient(135deg,#060607_0%,#0b0c0f_35%,#0a0a0b_100%)] text-zinc-100">
      <div className="mx-auto max-w-6xl px-4 py-8">
        <header className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
          <div className="space-y-1">
            <h1 className="text-2xl font-semibold tracking-tight">Resume Shortlister</h1>
            <p className="text-sm text-zinc-300/80">
              Dark minimal shortlist UI. Scoring = TF‑IDF + cosine similarity (like your Python script).
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              className="rounded-xl bg-white/10 px-4 py-2 text-sm font-medium text-zinc-100 ring-1 ring-white/10 hover:bg-white/15 disabled:opacity-50"
              onClick={runShortlist}
              disabled={parsing}
              title="Parse resumes and compute match scores"
            >
              {parsing ? "Scoring…" : "Run shortlist"}
            </button>
            <button
              className="rounded-xl bg-white/5 px-4 py-2 text-sm font-medium text-zinc-200 ring-1 ring-white/10 hover:bg-white/10 disabled:opacity-50"
              onClick={resetAll}
              disabled={parsing}
            >
              Reset
            </button>
          </div>
        </header>

        <div className="mt-6 grid gap-4 lg:grid-cols-[360px_1fr]">
          {/* Left panel */}
          <section className="rounded-2xl bg-white/5 p-4 ring-1 ring-white/10 backdrop-blur">
            <div className="space-y-4">
              <div>
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-zinc-100">Requirements</h2>
                  <span className="text-xs text-zinc-400">.txt</span>
                </div>

                <label className="mt-2 block rounded-xl bg-black/30 p-3 ring-1 ring-white/10 hover:bg-black/40">
                  <input
                    type="file"
                    accept=".txt,text/plain"
                    className="block w-full text-sm text-zinc-200 file:mr-3 file:rounded-lg file:border-0 file:bg-white/10 file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-zinc-100 hover:file:bg-white/15"
                    onChange={(e) => onPickRequirements(e.target.files?.[0] ?? null)}
                    disabled={parsing}
                  />
                  <div className="mt-2 text-xs text-zinc-400">
                    {reqFile ? `${reqFile.name} • ${bytesToSize(reqFile.size)}` : reqStats}
                  </div>
                </label>

                <div className="mt-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-zinc-300/80">Or paste requirements</span>
                    <span className="text-xs text-zinc-500">{reqText.length.toLocaleString()} chars</span>
                  </div>
                  <textarea
                    value={reqText}
                    onChange={(e) => setReqText(e.target.value)}
                    disabled={parsing}
                    className="mt-2 h-28 w-full resize-none rounded-xl bg-black/30 p-3 text-sm text-zinc-100 placeholder:text-zinc-500 ring-1 ring-white/10 focus:outline-none focus:ring-2 focus:ring-white/20"
                    placeholder="Paste the job requirements/description here…"
                  />
                  <div className="mt-2 text-xs text-zinc-400">Cleaned like Python: lowercase + letters/spaces only.</div>
                </div>
              </div>

              <div className="h-px bg-white/10" />

              <div>
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-zinc-100">Resumes</h2>
                  <span className="text-xs text-zinc-400">PDF/DOCX</span>
                </div>

                <label className="mt-2 block rounded-xl bg-black/30 p-3 ring-1 ring-white/10 hover:bg-black/40">
                  <input
                    type="file"
                    multiple
                    accept=".pdf,.docx,.doc,.txt,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain"
                    className="block w-full text-sm text-zinc-200 file:mr-3 file:rounded-lg file:border-0 file:bg-white/10 file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-zinc-100 hover:file:bg-white/15"
                    onChange={(e) => setResumes(Array.from(e.target.files ?? []))}
                    disabled={parsing}
                  />
                  <div className="mt-2 text-xs text-zinc-400">
                    {resumes.length ? `${resumes.length} file(s) selected` : "Choose multiple resumes"}
                  </div>
                </label>

                <div className="mt-3 flex items-center gap-2">
                  <label className="text-xs text-zinc-300/80">Min score (filter)</label>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    value={minScore}
                    onChange={(e) => setMinScore(Number(e.target.value))}
                    disabled={parsing}
                    className="w-full"
                  />
                  <span className="w-12 text-right text-xs tabular-nums text-zinc-200">{minScore}%</span>
                </div>

                <div className="mt-2 flex items-center gap-2">
                  <label className="text-xs text-zinc-300/80">Shortlist threshold</label>
                  <input
                    type="number"
                    min={0}
                    max={100}
                    value={threshold}
                    onChange={(e) => setThreshold(Math.max(0, Math.min(100, Number(e.target.value) || 0)))}
                    disabled={parsing}
                    className="w-20 rounded-xl bg-black/30 px-3 py-2 text-sm text-zinc-100 ring-1 ring-white/10 focus:outline-none focus:ring-2 focus:ring-white/20"
                  />
                  <span className="text-xs text-zinc-500">(Python default in your print logic: 50)</span>
                </div>

                <div className="mt-3 grid grid-cols-2 gap-2">
                  <div>
                    <label className="text-xs text-zinc-300/80">Sort</label>
                    <select
                      className="mt-1 w-full rounded-xl bg-black/30 px-3 py-2 text-sm text-zinc-100 ring-1 ring-white/10 focus:outline-none focus:ring-2 focus:ring-white/20"
                      value={sortKey}
                      onChange={(e) => setSortKey(e.target.value as SortKey)}
                      disabled={parsing}
                    >
                      <option value="score">Match %</option>
                      <option value="name">Name</option>
                      <option value="words">Word count</option>
                    </select>
                  </div>
                  <div>
                    <label className="text-xs text-zinc-300/80">Direction</label>
                    <select
                      className="mt-1 w-full rounded-xl bg-black/30 px-3 py-2 text-sm text-zinc-100 ring-1 ring-white/10 focus:outline-none focus:ring-2 focus:ring-white/20"
                      value={sortDir}
                      onChange={(e) => setSortDir(e.target.value as "asc" | "desc")}
                      disabled={parsing}
                    >
                      <option value="desc">Desc</option>
                      <option value="asc">Asc</option>
                    </select>
                  </div>
                </div>

                {parsing && (
                  <div className="mt-4 rounded-xl bg-black/30 p-3 ring-1 ring-white/10">
                    <div className="flex items-center justify-between text-xs text-zinc-300/80">
                      <span>Processing</span>
                      <span className="tabular-nums">
                        {progress.done}/{progress.total}
                      </span>
                    </div>
                    <div className="mt-2 h-2 overflow-hidden rounded-full bg-white/10">
                      <div
                        className="h-full bg-gradient-to-r from-zinc-200/70 to-white/70"
                        style={{ width: `${progress.total ? (progress.done / progress.total) * 100 : 0}%` }}
                      />
                    </div>
                    <div className="mt-2 text-xs text-zinc-500">All parsing/scoring happens locally in your browser.</div>
                  </div>
                )}

                {error && (
                  <div className="mt-4 rounded-xl bg-red-500/10 p-3 text-sm text-red-200 ring-1 ring-red-500/20">
                    {error}
                  </div>
                )}

                <div className="mt-4 text-xs text-zinc-500">
                  Note: legacy <span className="text-zinc-300">.doc</span> parsing is limited in-browser. Prefer{" "}
                  <span className="text-zinc-300">.pdf</span> or <span className="text-zinc-300">.docx</span>.
                </div>
              </div>
            </div>
          </section>

          {/* Right panel */}
          <section className="grid gap-4 lg:grid-cols-[360px_1fr]">
            <div className="rounded-2xl bg-white/5 ring-1 ring-white/10 backdrop-blur">
              <div className="flex items-center justify-between border-b border-white/10 px-4 py-3">
                <h2 className="text-sm font-semibold text-zinc-100">Results</h2>
                <span className="text-xs text-zinc-400">{filteredSorted.length} shown</span>
              </div>

              <div className="max-h-[66vh] overflow-auto p-2">
                {filteredSorted.length === 0 ? (
                  <div className="p-4 text-sm text-zinc-400">
                    Upload requirements + resumes, then click <span className="text-zinc-200">Run shortlist</span>.
                  </div>
                ) : (
                  <ul className="space-y-2">
                    {filteredSorted.map((r) => {
                      const active = r.id === selectedId;
                      const statusTone =
                        r.status === "Shortlisted"
                          ? "bg-emerald-500/10 text-emerald-100 ring-emerald-400/20"
                          : "bg-zinc-500/10 text-zinc-200 ring-white/10";

                      return (
                        <li key={r.id}>
                          <button
                            onClick={() => setSelectedId(r.id)}
                            className={cn(
                              "w-full rounded-xl p-3 text-left ring-1 transition",
                              active
                                ? "bg-white/10 ring-white/20"
                                : "bg-black/20 ring-white/10 hover:bg-black/30 hover:ring-white/15"
                            )}
                          >
                            <div className="flex items-start justify-between gap-3">
                              <div className="min-w-0">
                                <div className="flex items-center gap-2">
                                  <span className="inline-flex items-center rounded-lg bg-white/10 px-2 py-0.5 text-[11px] font-semibold text-zinc-200 ring-1 ring-white/10">
                                    {formatExtBadge(r.ext)}
                                  </span>
                                  <span className="truncate text-sm font-medium text-zinc-100">{r.name}</span>
                                </div>
                                <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-zinc-400">
                                  <span>{r.wordCount.toLocaleString()} words</span>
                                  <span className="text-zinc-600">•</span>
                                  <span>{bytesToSize(r.file.size)}</span>
                                  <span className="text-zinc-600">•</span>
                                  <span className={cn("rounded-lg px-2 py-0.5 ring-1", statusTone)}>{r.status}</span>
                                </div>
                              </div>

                              <div className="flex flex-col items-end gap-1">
                                <span className="text-sm font-semibold tabular-nums text-zinc-100">{r.score}%</span>
                                <div className="h-1.5 w-16 overflow-hidden rounded-full bg-white/10">
                                  <div
                                    className={cn(
                                      "h-full",
                                      r.score >= threshold
                                        ? "bg-gradient-to-r from-emerald-300/80 to-emerald-100/80"
                                        : "bg-gradient-to-r from-zinc-300/50 to-white/40"
                                    )}
                                    style={{ width: `${Math.max(0, Math.min(100, r.score))}%` }}
                                  />
                                </div>
                              </div>
                            </div>
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </div>
            </div>

            <div className="rounded-2xl bg-white/5 ring-1 ring-white/10 backdrop-blur">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 px-4 py-3">
                <div className="min-w-0">
                  <h2 className="truncate text-sm font-semibold text-zinc-100">Preview</h2>
                  <div className="mt-0.5 text-xs text-zinc-400">
                    {selected ? (
                      <span className="truncate">{selected.name} • {selected.score}% • {selected.status}</span>
                    ) : (
                      "Select a resume"
                    )}
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    className="rounded-xl bg-white/10 px-3 py-2 text-xs font-medium text-zinc-100 ring-1 ring-white/10 hover:bg-white/15 disabled:opacity-40"
                    onClick={openSelected}
                    disabled={!selected}
                    title="Open the original file in a new tab"
                  >
                    Open file
                  </button>
                </div>
              </div>

              {selected ? (
                <div className="grid gap-4 p-4 lg:grid-cols-[1fr_240px]">
                  <div className="space-y-3">
                    <div
                      ref={previewRef}
                      className="max-h-[54vh] overflow-auto rounded-xl bg-black/30 p-3 text-sm leading-relaxed text-zinc-100 ring-1 ring-white/10"
                    >
                      {selected.text ? (
                        <pre className="whitespace-pre-wrap break-words font-sans">{selected.text}</pre>
                      ) : (
                        <div className="text-zinc-400">No text extracted. (If this is a scanned PDF, it may need OCR.)</div>
                      )}
                    </div>

                    <div className="text-xs text-zinc-500">
                      This preview is extracted text; formatting may differ from the original.
                    </div>
                  </div>

                  <aside className="space-y-3">
                    <div className="rounded-xl bg-black/30 p-3 ring-1 ring-white/10">
                      <div className="text-xs font-semibold text-zinc-200">Top matching terms (TF‑IDF)</div>
                      <div className="mt-1 text-xs text-zinc-400">Terms that contributed most to cosine similarity.</div>
                      <div className="mt-3 max-h-[44vh] overflow-auto">
                        {selected.explain.length === 0 ? (
                          <div className="text-sm text-zinc-400">No overlapping terms after cleaning.</div>
                        ) : (
                          <ul className="space-y-2">
                            {selected.explain.map((m) => (
                              <li key={m.term} className="flex items-center justify-between gap-3">
                                <span className="truncate text-xs text-zinc-200">{m.term}</span>
                                <span className="rounded-md bg-white/10 px-2 py-0.5 text-xs tabular-nums text-zinc-100 ring-1 ring-white/10">
                                  {m.contribution.toFixed(4)}
                                </span>
                              </li>
                            ))}
                          </ul>
                        )}
                      </div>
                      <div className="mt-2 text-xs text-zinc-500">
                        Clean step matches Python: only a-z and spaces. (So "C++" becomes "c".)
                      </div>
                    </div>

                    <div className="rounded-xl bg-black/30 p-3 ring-1 ring-white/10">
                      <div className="text-xs font-semibold text-zinc-200">Job description (cleaned)</div>
                      <div className="mt-2 max-h-28 overflow-auto rounded-lg bg-black/30 p-2 text-[11px] text-zinc-200 ring-1 ring-white/10">
                        {reqClean || <span className="text-zinc-500">(empty)</span>}
                      </div>
                    </div>
                  </aside>
                </div>
              ) : (
                <div className="p-6 text-sm text-zinc-400">No resume selected.</div>
              )}
            </div>
          </section>
        </div>

        <footer className="mt-8 text-xs text-zinc-500">
          Want this as an actual Python desktop GUI (Tkinter/PySide) with folder-picking and opening files via OS? I can port this exact flow.
        </footer>
      </div>
    </div>
  );
}
