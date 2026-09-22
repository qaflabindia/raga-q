import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import ClipLibrary from "./components/ClipLibrary";
import QuantumPanel from "./components/QuantumPanel";
import UploadPanel from "./components/UploadPanel";

export default function App() {
  const [meta, setMeta] = useState(null);
  const [backends, setBackends] = useState([]);
  const [clips, setClips] = useState([]);
  const [models, setModels] = useState([]);
  const [selected, setSelected] = useState([]);
  const [offline, setOffline] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const [c, m] = await Promise.all([api.clips(), api.models()]);
      setClips(c);
      setModels(m);
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    Promise.all([api.meta(), api.backends()])
      .then(([m, b]) => { setMeta(m); setBackends(b); })
      .catch(() => setOffline(true));
    refresh();
  }, [refresh]);

  const hw = backends.filter((b) => b.available && b.hardware).length;

  return (
    <div className="min-h-screen">
      <header className="border-b border-stone-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-3 px-4 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigoq-600 to-saffron-500 text-lg font-bold text-white">
            ॐ
          </div>
          <div className="flex-1">
            <h1 className="text-lg font-semibold leading-tight">Raga-Q</h1>
            <p className="text-sm text-stone-500">Carnatic raga classification with a quantum fidelity kernel</p>
          </div>
          <span className={`rounded-full px-3 py-1 text-xs font-medium ${offline ? "bg-red-100 text-red-700" : "bg-emerald-100 text-emerald-800"}`}>
            {offline ? "API offline" : `API online · ${backends.filter((b) => b.available).length} backends${hw ? ` (${hw} hardware)` : ""}`}
          </span>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-5 px-4 py-6">
        <UploadPanel meta={meta} onUploaded={refresh} />
        <ClipLibrary clips={clips} meta={meta} selected={selected} setSelected={setSelected} onChange={refresh} />
        <QuantumPanel backends={backends} clips={clips} models={models} selected={selected} onTrained={refresh} meta={meta} />
        <p className="pb-6 text-center text-xs text-stone-400">
          Pipeline: WAV → mono 16 kHz, 60 s → pitch track → tonic-normalised swara profile → angle embedding → quantum kernel → SVM.
        </p>
      </main>
    </div>
  );
}
