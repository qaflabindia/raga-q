import { Fragment, useState } from "react";
import { api } from "../api";
import { SwaraBars } from "./Charts";
import ClipMetrics from "./ClipMetrics";

export default function ClipLibrary({ clips, meta, selected, setSelected, onChange }) {
  const ragas = Object.keys(meta?.ragas ?? {});
  const [open, setOpen] = useState(null);
  const toggle = (id) =>
    setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]));
  const allOn = clips.length > 0 && selected.length === clips.length;

  const relabel = async (id, label) => { await api.relabel(id, label); onChange(); };
  const remove = async (id) => {
    await api.remove(id);
    setSelected((s) => s.filter((x) => x !== id));
    onChange();
  };

  return (
    <section className="card">
      <header className="mb-4 flex flex-wrap items-center gap-3">
        <span className="step">2</span>
        <div className="flex-1">
          <h2 className="font-semibold">Clip library</h2>
          <p className="text-sm text-stone-500">
            Clips (up to 60 s) stored as blobs. Bars show each clip's swara profile (Sa and Pa darker) – the features that are angle-encoded into qubits.
          </p>
        </div>
        <span className="text-sm text-stone-500">{selected.length} selected</span>
      </header>

      {clips.length === 0 ? (
        <p className="rounded-lg bg-stone-50 p-6 text-center text-sm text-stone-500">No clips yet – upload some WAV files above.</p>
      ) : (
        <div className="-mx-2 overflow-x-auto">
          <table className="w-full min-w-[760px] text-sm">
            <thead>
              <tr className="text-left text-xs uppercase tracking-wide text-stone-500">
                <th className="px-2 py-2">
                  <input type="checkbox" aria-label="Select all" checked={allOn}
                         onChange={() => setSelected(allOn ? [] : clips.map((c) => c.id))} />
                </th>
                <th className="px-2">Clip</th>
                <th className="px-2">Listen</th>
                <th className="px-2">Raga label</th>
                <th className="px-2">Sa (Hz)</th>
                <th className="px-2">Swara profile</th>
                <th className="px-2" />
              </tr>
            </thead>
            <tbody>
              {clips.map((c) => (
                <Fragment key={c.id}>
                <tr className={`border-t border-stone-100 ${selected.includes(c.id) ? "bg-indigoq-50/60" : ""}`}>
                  <td className="px-2 py-2">
                    <input type="checkbox" aria-label={`Select ${c.filename}`}
                           checked={selected.includes(c.id)} onChange={() => toggle(c.id)} />
                  </td>
                  <td className="max-w-[180px] px-2">
                    <div className="truncate font-medium" title={c.filename}>{c.filename}</div>
                    <div className="text-xs text-stone-500">
                      #{c.id} · {c.duration_sec}s · {(c.blob_bytes / 1e6).toFixed(1)} MB
                    </div>
                  </td>
                  <td className="px-2">
                    <audio controls preload="none" src={api.audioUrl(c.id)} className="h-8 w-44" />
                  </td>
                  <td className="w-44 px-2">
                    <select className="input" value={c.raga_label ?? ""}
                            onChange={(e) => relabel(c.id, e.target.value)}>
                      <option value="">— unlabelled —</option>
                      {[...new Set([...ragas, c.raga_label].filter(Boolean))].map((r) => <option key={r}>{r}</option>)}
                    </select>
                  </td>
                  <td className="px-2 tabular-nums">
                    {c.tonic_hz}
                    <span className="ml-1 text-xs text-stone-400">{c.tonic_source === "user" ? "set" : "auto"}</span>
                  </td>
                  <td className="px-2"><SwaraBars profile={c.profile} /></td>
                  <td className="whitespace-nowrap px-2 text-right">
                    <button className="mr-3 text-indigoq-700 hover:underline" aria-expanded={open === c.id}
                            onClick={() => setOpen(open === c.id ? null : c.id)}>
                      {open === c.id ? "Hide metrics" : "Metrics"}
                    </button>
                    <button className="text-stone-400 hover:text-red-600" onClick={() => remove(c.id)}
                            aria-label={`Delete ${c.filename}`}>Delete</button>
                  </td>
                </tr>
                {open === c.id && (
                  <tr><td colSpan={7} className="p-0"><ClipMetrics clip={c} /></td></tr>
                )}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
