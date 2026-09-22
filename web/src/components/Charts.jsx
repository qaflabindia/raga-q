const SHORT = ["S", "R1", "R2", "G2", "G3", "M1", "M2", "P", "D1", "D2", "N2", "N3"];

/** 12-bar swara profile (tonic-normalised pitch-class weights). */
export function SwaraBars({ profile, highlight = [], height = 36, labels = false }) {
  if (!profile) return null;
  const w = 10, gap = 2, width = 12 * (w + gap);
  return (
    <svg width={width} height={height + (labels ? 12 : 0)} role="img"
         aria-label={`Swara profile: ${profile.map((v, i) => `${SHORT[i]} ${Math.round(v * 100)}%`).join(", ")}`}>
      {profile.map((v, i) => {
        const h = Math.max(1, v * height);
        const on = highlight.includes(i);
        return (
          <g key={i}>
            <title>{`${SHORT[i]}: ${Math.round(v * 100)}%`}</title>
            <rect x={i * (w + gap)} y={height - h} width={w} height={h} rx={2}
                  className={on ? "fill-saffron-500" : i === 0 || i === 7 ? "fill-indigoq-700" : "fill-indigoq-500"} />
            {labels && (
              <text x={i * (w + gap) + w / 2} y={height + 10} textAnchor="middle"
                    className="fill-stone-500" fontSize="7">{SHORT[i]}</text>
            )}
          </g>
        );
      })}
    </svg>
  );
}

/** Quantum kernel matrix heat-map, grouped by raga label. */
export function KernelHeatmap({ matrix, labels, projected = false }) {
  const n = matrix.length;
  const cell = Math.max(14, Math.min(34, Math.floor(300 / n)));
  const flat = matrix.flatMap((r, i) => r.filter((_, j) => j !== i));
  const lo = Math.min(...flat), hi = Math.max(...flat, lo + 1e-6);
  const shade = (v) => 0.08 + 0.92 * Math.min(1, Math.max(0, (v - lo) / (hi - lo)));
  const order = labels.map((l, i) => [l, i]).sort((a, b) => a[0].localeCompare(b[0])).map((x) => x[1]);
  return (
    <div className="overflow-x-auto">
      <svg width={n * cell + 130} height={n * cell + 4} role="img" aria-label="Quantum kernel matrix">
        {order.map((i, r) => (
          <g key={i}>
            <text x={122} y={r * cell + cell / 2 + 4} textAnchor="end" fontSize="10" className="fill-stone-600">
              {labels[i].length > 17 ? labels[i].slice(0, 16) + "…" : labels[i]}
            </text>
            {order.map((j, c) => {
              const v = matrix[i][j];
              return (
                <rect key={j} x={130 + c * cell} y={r * cell} width={cell - 1} height={cell - 1} rx={2}
                      fill={`rgba(79,70,229,${shade(v)})`}>
                  <title>{`${labels[i]} × ${labels[j]}: ${v.toFixed(3)}`}</title>
                </rect>
              );
            })}
          </g>
        ))}
      </svg>
      <p className="mt-1 text-xs text-stone-500">
        Darker = {projected ? "closer Bloch vectors, exp(−γ‖b(x)−b(y)‖²/median)" : "higher fidelity |⟨φ(x)|φ(y)⟩|²"} (colour scaled to the off-diagonal range {lo.toFixed(2)}–{hi.toFixed(2)}). Same-raga blocks should be dark along the diagonal.
      </p>
    </div>
  );
}

export function ScoreBars({ scores, top }) {
  const max = Math.max(...Object.values(scores));
  return (
    <div className="space-y-1.5">
      {Object.entries(scores).map(([raga, v]) => (
        <div key={raga} className="flex items-center gap-2 text-sm">
          <span className={`w-36 truncate ${raga === top ? "font-semibold" : "text-stone-600"}`}>{raga}</span>
          <div className="h-2.5 flex-1 rounded-full bg-stone-100">
            <div className={`h-2.5 rounded-full ${raga === top ? "bg-saffron-500" : "bg-indigoq-500/60"}`}
                 style={{ width: `${(v / max) * 100}%` }} />
          </div>
          <span className="w-12 text-right tabular-nums text-stone-500">{(v * 100).toFixed(1)}%</span>
        </div>
      ))}
    </div>
  );
}
