import { useRef, useState } from "react";
import { api } from "../api";

// Carnatic sruti (kattai) -> pitch of Sa. Only the pitch class matters to the
// classifier, so one octave is enough.
export const SRUTIS = [
  ["1 (C)", 130.81], ["1½ (C♯)", 138.59], ["2 (D)", 146.83], ["2½ (D♯)", 155.56],
  ["3 (E)", 164.81], ["4 (F)", 174.61], ["4½ (F♯)", 185.0], ["5 (G)", 196.0],
  ["5½ (G♯)", 207.65], ["6 (A)", 220.0], ["6½ (A♯)", 233.08], ["7 (B)", 246.94],
];

export default function UploadPanel({ meta, onUploaded }) {
  const [items, setItems] = useState([]);
  const [startSec, setStartSec] = useState(0);
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState(null);
  const [drag, setDrag] = useState(false);
  const inputRef = useRef();
  const max = meta?.max_files ?? 10;
  const ragas = Object.keys(meta?.ragas ?? {});

  const addFiles = (fileList) => {
    const wavs = [...fileList].filter((f) => /\.wav$/i.test(f.name) || f.type.includes("wav"));
    const skipped = fileList.length - wavs.length;
    setItems((prev) => {
      const next = [...prev, ...wavs.map((file) => ({ file, label: "", tonic: "" }))];
      setReport({
        info: [skipped && `${skipped} non-WAV file(s) skipped`, next.length > max && `Only the first ${max} files are kept`]
          .filter(Boolean).join(". ") || null,
      });
      return next.slice(0, max);
    });
  };

  const update = (i, patch) => setItems((prev) => prev.map((it, k) => (k === i ? { ...it, ...patch } : it)));

  const submit = async () => {
    setBusy(true);
    setReport(null);
    try {
      const res = await api.upload(items, startSec);
      setReport(res);
      setItems([]);
      onUploaded();
    } catch (e) {
      setReport({ fatal: e.message });
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="card">
      <header className="mb-4 flex items-center gap-3">
        <span className="step">1</span>
        <div>
          <h2 className="font-semibold">Upload recordings</h2>
          <p className="text-sm text-stone-500">
            Up to {max} WAV files. Each is mixed to mono, resampled to 16 kHz and cut to a {meta?.clip_seconds ?? 60}-second clip.
          </p>
        </div>
      </header>

      <div
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); addFiles(e.dataTransfer.files); }}
        onClick={() => inputRef.current.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inputRef.current.click()}
        role="button" tabIndex={0}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-8 text-center transition ${
          drag ? "border-indigoq-500 bg-indigoq-50" : "border-stone-300 hover:border-indigoq-500 hover:bg-stone-50"}`}
      >
        <p className="font-medium">Drop WAV files here or click to choose</p>
        <p className="text-sm text-stone-500">{items.length}/{max} selected</p>
        <input ref={inputRef} type="file" accept=".wav,audio/wav,audio/x-wav" multiple hidden
               onChange={(e) => { addFiles(e.target.files); e.target.value = ""; }} />
      </div>

      {items.length > 0 && (
        <div className="mt-4 space-y-2">
          <div className="hidden grid-cols-12 gap-2 px-1 sm:grid">
            <span className="label col-span-5">File</span>
            <span className="label col-span-4">Raga label (for training)</span>
            <span className="label col-span-3">Sruti / Sa</span>
          </div>
          {items.map((it, i) => (
            <div key={i} className="grid grid-cols-12 items-center gap-2 rounded-lg bg-stone-50 p-2">
              <div className="col-span-12 flex items-center gap-2 sm:col-span-5">
                <button className="text-stone-400 hover:text-red-600" aria-label={`Remove ${it.file.name}`}
                        onClick={() => setItems((p) => p.filter((_, k) => k !== i))}>✕</button>
                <span className="truncate text-sm">{it.file.name}</span>
                <span className="ml-auto shrink-0 text-xs text-stone-400">{(it.file.size / 1e6).toFixed(1)} MB</span>
              </div>
              <div className="col-span-7 sm:col-span-4">
                <input className="input" list="raga-list" placeholder="Unknown – classify later"
                       value={it.label} onChange={(e) => update(i, { label: e.target.value })} />
              </div>
              <div className="col-span-5 sm:col-span-3">
                <select className="input" value={it.tonic} onChange={(e) => update(i, { tonic: e.target.value })}>
                  <option value="">Auto-detect</option>
                  {SRUTIS.map(([n, hz]) => <option key={n} value={hz}>{n}</option>)}
                </select>
              </div>
            </div>
          ))}
          <datalist id="raga-list">{ragas.map((r) => <option key={r} value={r} />)}</datalist>

          <div className="flex flex-wrap items-end gap-3 pt-2">
            <label className="w-40">
              <span className="label">Clip starts at (s)</span>
              <input type="number" min="0" className="input" value={startSec}
                     onChange={(e) => setStartSec(Number(e.target.value))} />
            </label>
            <p className="flex-1 text-xs text-stone-500">
              Tip: set the sruti if you know it. Auto-detection finds Sa from the tanpura drone; for recordings without a drone, such as scale demonstrations, enter the sruti.
            </p>
            <button className="btn-primary" disabled={busy} onClick={submit}>
              {busy ? "Parsing & storing…" : `Upload ${items.length} clip${items.length > 1 ? "s" : ""}`}
            </button>
          </div>
        </div>
      )}

      {report && (
        <div className="mt-3 space-y-1 text-sm" aria-live="polite">
          {report.info && <p className="text-stone-600">{report.info}</p>}
          {report.fatal && <p className="text-red-600">{report.fatal}</p>}
          {report.saved?.length > 0 && <p className="text-emerald-700">Stored {report.saved.length} clip(s) in PostgreSQL.</p>}
          {report.errors?.map((e) => <p key={e.filename} className="text-red-600">{e.filename}: {e.error}</p>)}
        </div>
      )}
    </section>
  );
}
