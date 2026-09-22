import { useEffect, useState } from "react";
import { api } from "../api";
import { KernelHeatmap, ScoreBars } from "./Charts";

const pct = (v) => (v == null ? "–" : `${Math.round(v * 100)}%`);
const num = (v) => (v == null ? "–" : v.toFixed(2));
const ci = (m) => (m?.accuracy_ci95 ? `${pct(m.accuracy_ci95[0])}–${pct(m.accuracy_ci95[1])}` : "–");
const correct = (m) => (m?.n_scored ? `${Math.round(m.accuracy * m.n_scored)} of ${m.n_scored}` : "–");
const METRIC_ROWS = [
  ["accuracy", "Accuracy", pct], ["balanced_accuracy", "Balanced accuracy", pct], ["macro_f1", "Macro-F1", num],
  ["mcc", "MCC", num], ["kappa", "Cohen's kappa", num],
];

export default function QuantumPanel({ backends, clips, models, selected, onTrained, meta }) {
  // Default: the projected quantum kernel with its pre-registered settings (Ch. 30.17)
  const [cfg, setCfg] = useState({ backend: "local", kernel: "projected", n_qubits: 12, layers: 1, bandwidth: 0.8,
                                   gamma: 1, shots: 1024, feature_set: "swara24", entangler: "zz", C: 1, auto_tune: true });
  const [trainIds, setTrainIds] = useState("labelled");
  const [lastModel, setLastModel] = useState(null);
  const [modelId, setModelId] = useState("");
  const [results, setResults] = useState([]);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    if (!modelId && models.length) setModelId(String(models[0].id));
  }, [models, modelId]);

  const labelled = clips.filter((c) => c.raga_label);
  const zeroShot = trainIds === "templates";
  const labelRagas = [...new Set(labelled.map((c) => c.raga_label))].filter((r) => meta?.ragas?.[r]);
  const templateRagas = labelRagas.length >= 2 ? labelRagas.sort() : Object.keys(meta?.ragas ?? {}).sort();
  const trainSet = trainIds === "selected" ? labelled.filter((c) => selected.includes(c.id)) : labelled;
  const nRagas = zeroShot ? templateRagas.length : new Set(trainSet.map((c) => c.raga_label)).size;
  const nTrain = zeroShot ? templateRagas.length : trainSet.length;
  const projected = !zeroShot && cfg.kernel === "projected";
  const nCircuits = projected ? 3 * nTrain : (nTrain * (nTrain - 1)) / 2;
  const chosen = backends.find((b) => b.id === cfg.backend);
  const model = models.find((m) => String(m.id) === modelId);

  // Below 30 clips a single accuracy number (often 100%) says little: lead with the plausible range.
  const small = lastModel && lastModel.metrics?.n_clips != null && lastModel.metrics.n_clips < 30;
  const set = (k) => (e) => setCfg({ ...cfg, [k]: e.target.type === "number" ? Number(e.target.value)
    : e.target.type === "checkbox" ? e.target.checked : e.target.value });
  const nq = cfg.feature_set === "swara24" ? Math.max(12, cfg.n_qubits) : cfg.n_qubits;
  const setKernel = (e) => {
    const k = e.target.value;
    const d = meta?.pqk_default ?? { feature_set: "swara24", n_qubits: 12, layers: 1, entangler: "zz", bandwidth: 0.8, gamma: 1 };
    setCfg(k === "projected"
      ? { ...cfg, kernel: k, feature_set: d.feature_set, n_qubits: d.n_qubits, layers: d.layers, entangler: d.entangler, bandwidth: d.bandwidth, gamma: d.gamma }
      : { ...cfg, kernel: k, feature_set: "swara12", n_qubits: 6, layers: 1, entangler: "cx", bandwidth: 0.3 });
  };
  const modelKernel = (m) => m?.config?.kernel === "projected" ? "projected" : "fidelity";

  const train = async () => {
    setBusy("train"); setError("");
    try {
      const m = await api.train(zeroShot
        ? { backend: cfg.backend, n_qubits: 6, layers: 1, bandwidth: 0.3, shots: cfg.shots, entangler: "cx", templates: templateRagas }
        : { ...cfg, clip_ids: trainSet.map((c) => c.id) });
      setLastModel(m);
      setModelId(String(m.id));
      onTrained();
    } catch (e) { setError(e.message); } finally { setBusy(""); }
  };

  const classify = async () => {
    setBusy("classify"); setError("");
    try {
      const res = await api.classify({ model_id: Number(modelId), clip_ids: selected });
      setResults(res.results);
    } catch (e) { setError(e.message); } finally { setBusy(""); }
  };

  return (
    <>
      <section className="card">
        <header className="mb-4 flex items-center gap-3">
          <span className="step">3</span>
          <div>
            <h2 className="font-semibold">Train the quantum kernel</h2>
            <p className="text-sm text-stone-500">
              {projected
                ? "Projected kernel: each clip's circuit is measured in the X, Y and Z bases (3 circuits per clip) to get every qubit's Bloch vector; clips are compared on those vectors and an SVM is fitted."
                : "Fidelity kernel: each pair of clips becomes one compute–uncompute circuit U(x)U†(y); the all-zeros probability is their similarity. An SVM is fitted on that kernel."}
            </p>
          </div>
        </header>

        <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
          <label className="col-span-2">
            <span className="label">Quantum backend</span>
            <select className="input" value={cfg.backend} onChange={set("backend")}>
              {backends.map((b) => (
                <option key={b.id} value={b.id} disabled={!b.available}>
                  {b.label}{b.available ? "" : " (not set up)"}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span className="label">Qubits</span>
            <input type="number" min="2" max="12" className="input" value={cfg.n_qubits} onChange={set("n_qubits")} />
          </label>
          <label>
            <span className="label">Layers</span>
            <input type="number" min="1" max="4" className="input" value={cfg.layers} onChange={set("layers")} />
          </label>
          <label>
            <span className="label">Bandwidth</span>
            <input type="number" min="0.05" max="1" step="0.05" className="input" value={cfg.bandwidth} onChange={set("bandwidth")} />
          </label>
          <label>
            <span className="label">Shots</span>
            <input type="number" min="0" step="256" className="input" value={cfg.shots} onChange={set("shots")} />
          </label>
        </div>
        <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-6">
          <label className="col-span-2">
            <span className="label">Quantum kernel</span>
            <select className="input" value={cfg.kernel} onChange={setKernel} disabled={zeroShot}>
              <option value="projected">Projected (Bloch vectors) · recommended</option>
              <option value="fidelity">Fidelity |⟨φ(x)|φ(y)⟩|²</option>
            </select>
          </label>
          {projected && (
            <label>
              <span className="label">Kernel width γ</span>
              <input type="number" min="0.25" max="8" step="0.25" className="input" value={cfg.gamma} onChange={set("gamma")} disabled={cfg.auto_tune} />
            </label>
          )}
        </div>
        <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-6">
          <label className="col-span-2">
            <span className="label">Features</span>
            <select className="input" value={cfg.feature_set} onChange={set("feature_set")}>
              <option value="swara12">Swara profile · 12 bins</option>
              <option value="swara24">Quarter-tone profile · 24 bins (12 qubits)</option>
              <option value="rich">Rich · tonal + temporal metrics (PCA)</option>
            </select>
          </label>
          <label>
            <span className="label">Entangler</span>
            <select className="input" value={cfg.entangler} onChange={set("entangler")} disabled={cfg.auto_tune}>
              <option value="cx">CNOT ring</option>
              <option value="zz">ZZ interaction</option>
            </select>
          </label>
          <label>
            <span className="label">SVM C</span>
            <input type="number" min="0.1" step="0.1" className="input" value={cfg.C} onChange={set("C")} disabled={cfg.auto_tune} />
          </label>
          <label className="col-span-2 flex items-center gap-2 self-end rounded-lg border border-stone-200 px-3 py-2 text-sm">
            <input type="checkbox" checked={cfg.auto_tune} onChange={set("auto_tune")} />
            <span><strong>Auto-tune</strong> layers, entangler, bandwidth{projected ? ", γ" : ""} and C on the free exact simulator first ({projected ? 384 : 64} settings, nested scoring)</span>
          </label>
        </div>
        {chosen && <p className="mt-2 text-xs text-stone-500">{chosen.note}{chosen.hardware && " Hardware results include device noise; compare with a simulator run."}</p>}

        <div className="mt-4 flex flex-wrap items-center gap-3">
          <select className="input w-auto" value={trainIds} onChange={(e) => setTrainIds(e.target.value)}>
            <option value="labelled">Train on all labelled clips</option>
            <option value="selected">Train on selected labelled clips</option>
            <option value="templates">Zero-shot: textbook swara sets (no training clips)</option>
          </select>
          <span className="text-sm text-stone-600">
            {zeroShot ? `${nRagas} raga templates` : `${trainSet.length} clips`} · {nRagas} ragas · <strong>{nCircuits}</strong> circuits × {cfg.shots || "exact"} shots on {zeroShot ? 6 : nq} qubits
          </span>
          <button className="btn-primary ml-auto" onClick={train} disabled={busy || nRagas < 2}>
            {busy === "train" ? "Running circuits…" : "Train model"}
          </button>
        </div>
        {nRagas < 2 && <p className="mt-2 text-sm text-saffron-700">Label clips from at least two different ragas to train.</p>}
        {zeroShot && (
          <p className="mt-2 text-xs text-stone-500">
            Zero-shot uses one template per raga – the swaras it allows ({templateRagas.join(", ")}) – and no recordings, so every
            labelled clip becomes a fair test. Use it when you have one recording per raga. Each clip is compared by swara presence.
          </p>
        )}

        {lastModel && (
          <div className="mt-5 grid gap-5 border-t border-stone-100 pt-5 lg:grid-cols-2">
            <div>
              <h3 className="mb-2 text-sm font-semibold">Model #{lastModel.id} · {lastModel.backend}</h3>
              {lastModel.config?.mode === "templates" ? (
                <p className="rounded-lg bg-indigoq-50 p-3 text-sm text-indigoq-900">
                  Zero-shot model: {lastModel.n_train} raga templates, no training recordings. Accuracy is measured by classifying
                  your labelled clips in step 4 – every one is a fair test.
                </p>
              ) : (<>
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-left text-xs uppercase tracking-wide text-stone-500">
                    <th className="py-1">Metric</th>
                    <th className="py-1 text-right text-indigoq-700">Quantum kernel</th>
                    <th className="py-1 text-right">Classical RBF{lastModel.config?.tuning?.classical?.feature_set ? ` (${lastModel.config.tuning.classical.feature_set})` : ""}</th>
                  </tr>
                </thead>
                <tbody>
                  {small ? (
                    <>
                      <tr className="border-t border-stone-100">
                        <td className="py-1.5">Plausible accuracy (95% range)</td>
                        <td className="py-1.5 text-right tabular-nums font-semibold text-indigoq-700">{ci(lastModel.metrics.loo_quantum)}</td>
                        <td className="py-1.5 text-right tabular-nums">{ci(lastModel.metrics.loo_classical_rbf)}</td>
                      </tr>
                      <tr className="border-t border-stone-100 text-stone-500">
                        <td className="py-1.5">Held-out clips correct</td>
                        <td className="py-1.5 text-right tabular-nums">{correct(lastModel.metrics.loo_quantum)}</td>
                        <td className="py-1.5 text-right tabular-nums">{correct(lastModel.metrics.loo_classical_rbf)}</td>
                      </tr>
                    </>
                  ) : METRIC_ROWS.map(([k, label, f]) => {
                    const q = lastModel.metrics.loo_quantum?.[k], c = lastModel.metrics.loo_classical_rbf?.[k];
                    return (
                      <tr key={k} className="border-t border-stone-100">
                        <td className="py-1.5">{label}</td>
                        <td className={`py-1.5 text-right tabular-nums font-semibold ${q > c ? "text-indigoq-700" : ""}`}>{f(q)}</td>
                        <td className={`py-1.5 text-right tabular-nums ${c > q ? "font-semibold" : ""}`}>{f(c)}</td>
                      </tr>
                    );
                  })}
                  {!small && (
                  <tr className="border-t border-stone-100 text-stone-500">
                    <td className="py-1.5">Accuracy, 95% interval</td>
                    <td className="py-1.5 text-right tabular-nums">{ci(lastModel.metrics.loo_quantum)}</td>
                    <td className="py-1.5 text-right tabular-nums">{ci(lastModel.metrics.loo_classical_rbf)}</td>
                  </tr>)}
                </tbody>
              </table>
              <p className="mt-1 text-xs text-stone-500">
                Estimated by {lastModel.metrics.estimate} on {lastModel.metrics.n_clips} clips.
              </p>
              {lastModel.metrics.warning && (
                <p className="mt-2 rounded-lg border border-red-200 bg-red-50 px-2 py-1.5 text-xs text-red-800" role="note">
                  <strong>Small sample.</strong> {lastModel.metrics.warning}
                </p>
              )}
              </>)}
              <p className="mt-2 text-xs text-stone-500">
                {modelKernel(lastModel) === "projected" ? `Projected kernel (γ ${lastModel.config?.gamma})` : "Fidelity kernel"} ·
                {" "}Features: {lastModel.config?.feature_set} ({lastModel.config?.raw_dims} → {lastModel.config?.encoded_dims} values) ·
                {" "}{lastModel.n_qubits} qubits · {lastModel.layers} layer(s) · {lastModel.config?.entangler === "zz" ? "ZZ" : "CNOT"} entangler ·
                bandwidth {lastModel.bandwidth} · C {lastModel.config?.C}
              </p>
              {lastModel.config?.tuning && (
                <p className="mt-1 rounded-lg bg-saffron-50 px-2 py-1 text-xs text-saffron-700">
                  Auto-tuned on the exact simulator across {lastModel.config.tuning.settings_tried} settings; {lastModel.config.tuning.settings_tied_best} tied
                  for best and the simplest was kept. The selection score ({pct(lastModel.config.tuning.selection_accuracy_optimistic)}) is measured on the
                  same clips that chose the settings, so it is not an accuracy; the table above uses nested scoring instead.
                </p>
              )}
              <p className="mt-3 text-xs text-stone-500">
                {lastModel.metrics.circuits} circuits · {lastModel.metrics.qubits} qubits · {lastModel.metrics.gates_per_circuit} gates
                ({lastModel.metrics.two_qubit_gates} CNOTs) per circuit · run at {new Date(lastModel.run_metadata.run_at).toLocaleString()}
                {lastModel.run_metadata.device && ` · device ${lastModel.run_metadata.device}`}
                {lastModel.run_metadata.cost_usd != null && ` · cost $${lastModel.run_metadata.cost_usd.toFixed(2)}`}
              </p>
              <details className="mt-3">
                <summary className="cursor-pointer text-sm text-indigoq-700">Example circuit (OpenQASM 3)</summary>
                <pre className="mt-2 max-h-64 overflow-auto rounded-lg bg-stone-900 p-3 text-xs text-stone-100">
                  {lastModel.run_metadata.example_qasm3}
                </pre>
              </details>
            </div>
            <KernelHeatmap matrix={lastModel.kernel_matrix} labels={lastModel.train_labels} projected={modelKernel(lastModel) === "projected"} />
          </div>
        )}
      </section>

      <section className="card">
        <header className="mb-4 flex items-center gap-3">
          <span className="step">4</span>
          <div>
            <h2 className="font-semibold">Classify ragas</h2>
            <p className="text-sm text-stone-500">
              Select clips in the library and pick a trained model. {modelKernel(model) === "projected"
                ? "Projected models run 3 circuits per clip, however many clips they were trained on."
                : "Fidelity models run one circuit per training clip."}
            </p>
          </div>
        </header>
        <div className="flex flex-wrap items-center gap-3">
          <select className="input w-auto min-w-[16rem]" value={modelId} onChange={(e) => setModelId(e.target.value)}>
            {models.length === 0 && <option value="">No models yet</option>}
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                #{m.id} · {m.backend} · {m.config?.mode === "templates" ? `zero-shot · ${m.n_train} raga templates`
                  : `${m.n_train} clips · ${m.ragas.length} ragas · ${m.metrics.n_clips != null && m.metrics.n_clips < 30
                      ? `accuracy ${ci(m.metrics.loo_quantum)}` : `nested accuracy ${pct(m.metrics.loo_accuracy_quantum)}`}`}
              </option>
            ))}
          </select>
          <span className="text-sm text-stone-600">
            {selected.length} clip(s) × {model?.n_train ?? 0} circuits
          </span>
          <button className="btn-accent ml-auto" onClick={classify} disabled={busy || !modelId || !selected.length}>
            {busy === "classify" ? "Classifying…" : "Classify selected"}
          </button>
        </div>

        {error && <p className="mt-3 text-sm text-red-600" role="alert">{error}</p>}

        {results.length > 0 && (() => {
          const fair = results.filter((r) => r.true_label && !r.clip_in_training_set);
          const hit = fair.filter((r) => r.raga === r.true_label).length;
          if (!fair.length) return null;
          const n = fair.length, p = hit / n, z = 1.96, d = 1 + z * z / n;
          const c = (p + z * z / (2 * n)) / d, h = (z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d;
          return (
            <div className="mt-4 rounded-lg border border-stone-200 bg-stone-50 px-3 py-2 text-sm">
              Plausible accuracy on unseen clips: <strong>{Math.round(Math.max(0, c - h) * 100)}–{Math.round(Math.min(1, c + h) * 100)}%</strong>
              {" "}(95% range; {hit} of {n} labelled clips not used in training were correct).
              {n < 30 && <span className="text-stone-500"> With only {n} clips the true accuracy could be anywhere in that range; test on more recordings before quoting a figure.</span>}
            </div>
          );
        })()}
        {results.length > 0 && (
          <div className="mt-5 grid gap-4 md:grid-cols-2">
            {results.map((r) => {
              const correct = r.true_label && r.true_label === r.raga;
              return (
                <article key={r.prediction_id} className="rounded-xl border border-stone-200 p-4">
                  <div className="mb-3 flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <p className="truncate text-xs text-stone-500">{r.filename}</p>
                      <p className="text-xl font-semibold">{r.raga}</p>
                    </div>
                    {r.true_label && (
                      <span className={`shrink-0 rounded-full px-2 py-0.5 text-xs font-medium ${correct ? "bg-emerald-100 text-emerald-800" : "bg-red-100 text-red-700"}`}>
                        {correct ? "matches label" : `labelled ${r.true_label}`}
                      </span>
                    )}
                  </div>
                  <ScoreBars scores={r.scores} top={r.raga} />
                  <p className="mt-3 text-xs text-stone-500">
                    Relative quantum-kernel similarity to each raga's {model?.config?.mode === "templates" ? "template" : "training clips"} · {r.backend} · {r.circuits} circuits · {r.shots || "exact"} shots
                    {r.clip_in_training_set && " · this clip was in the training set, so the match is not a fair test"}
                  </p>
                </article>
              );
            })}
          </div>
        )}
      </section>
    </>
  );
}
