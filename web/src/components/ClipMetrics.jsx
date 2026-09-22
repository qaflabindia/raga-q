import { SwaraBars } from "./Charts";

const SHORT = ["S", "R1", "R2", "G2", "G3", "M1", "M2", "P", "D1", "D2", "N2", "N3"];

const fmt = (v, d = 2) => (typeof v === "number" ? (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(d)) : "–");
const pct = (v) => (typeof v === "number" ? `${Math.round(v * 100)}%` : "–");

function Stat({ label, value, hint }) {
  return (
    <div className="rounded-lg bg-stone-50 px-2.5 py-1.5" title={hint}>
      <div className="text-[11px] uppercase tracking-wide text-stone-500">{label}</div>
      <div className="text-sm font-semibold tabular-nums">{value}</div>
    </div>
  );
}

function Group({ title, note, children }) {
  return (
    <div className="rounded-xl border border-stone-200 bg-white p-3">
      <div className="mb-2 flex items-baseline justify-between gap-2">
        <h4 className="text-sm font-semibold">{title}</h4>
        <span className="text-[11px] text-stone-400">{note}</span>
      </div>
      {children}
    </div>
  );
}

function Bars({ values, labels, color = "bg-indigoq-500" }) {
  const max = Math.max(...values.map(Math.abs), 1e-9);
  return (
    <div className="flex h-16 items-end gap-[2px] overflow-hidden">
      {values.map((v, i) => (
        <div key={i} className="flex flex-1 flex-col items-center justify-end" title={`${labels?.[i] ?? i}: ${fmt(v, 3)}`}>
          <div className={`w-full rounded-sm ${v < 0 ? "bg-saffron-400" : color}`} style={{ height: `${Math.max(2, (Math.abs(v) / max) * 40)}px` }} />
          {labels && <span className="mt-0.5 text-[8px] text-stone-400">{labels[i]}</span>}
        </div>
      ))}
    </div>
  );
}

/** Tonal, temporal, vocal, core and spatial metrics for one clip. */
export default function ClipMetrics({ clip }) {
  const m = clip.metrics;
  if (!m) {
    return <p className="p-3 text-sm text-stone-500">No rich metrics for this clip – it was uploaded before v2. Re-upload it to compute them.</p>;
  }
  const { tonal: t, temporal: tm, vocal: v, core: c, spatial: s } = m;
  return (
    <div className="grid gap-3 bg-stone-50/70 p-3 md:grid-cols-2 xl:grid-cols-3">
      <Group title="Tonal" note="describes the raga">
        <div className="mb-2 flex items-end gap-3">
          <SwaraBars profile={t.swara12} labels height={40} />
          <span className="text-[11px] text-stone-500">Sa {clip.tonic_hz} Hz · {clip.tonic_source === "user" ? "set" : `auto (${clip.tonic_method})`}</span>
        </div>
        <div className="mb-2"><Bars values={t.swara24} /><p className="text-[11px] text-stone-500">24 quarter-tone bins (gamaka position)</p></div>
        <div className="grid grid-cols-3 gap-1.5">
          <Stat label="Lower oct." value={pct(t.register_lower)} />
          <Stat label="Middle oct." value={pct(t.register_middle)} />
          <Stat label="Upper oct." value={pct(t.register_upper)} />
          <Stat label="Off-grid" value={pct(t.gamaka_offgrid_ratio)} hint="Share of voiced frames more than 30 cents from a swara (gamaka)" />
          <Stat label="Mean dev." value={`${fmt(t.gamaka_mean_abs_dev_cents, 1)} ¢`} />
          <Stat label="Entropy" value={`${fmt(t.profile_entropy_bits)} bits`} hint="Spread of the 12-swara profile" />
          <Stat label="Drone clarity" value={pct(t.drone_clarity)} hint="Energy share of the six strongest pitch classes in the sustained spectrum" />
        </div>
      </Group>

      <Group title="Temporal" note="describes the raga's movement">
        <div className="mb-2"><Bars values={tm.nyasa12} labels={SHORT} color="bg-saffron-500" /><p className="text-[11px] text-stone-500">Nyasa: swaras where notes of 0.6 s or more rest</p></div>
        <div className="grid grid-cols-3 gap-1.5">
          <Stat label="Notes / s" value={fmt(tm.note_rate_per_s)} />
          <Stat label="Mean note" value={`${fmt(tm.note_duration_mean_s)} s`} />
          <Stat label="Long notes" value={pct(tm.long_note_ratio)} />
          <Stat label="Stepwise" value={pct(tm.stepwise_ratio)} hint="Transitions of 2.5 semitones or less" />
          <Stat label="Leaps" value={pct(tm.leap_ratio)} hint="Transitions of more than 4.5 semitones" />
          <Stat label="Ascending" value={pct(tm.ascending_ratio)} />
          <Stat label="Trans. entropy" value={tm.transition_entropy_bits == null ? "–" : `${fmt(tm.transition_entropy_bits)} bits`} />
          <Stat label="Pitch velocity" value={tm.pitch_velocity_cents_per_s == null ? "–" : `${fmt(tm.pitch_velocity_cents_per_s)} ¢/s`} />
        </div>
      </Group>

      <Group title="Vocal" note="describes the performer">
        <div className="grid grid-cols-2 gap-1.5">
          <Stat label="Oscillation rate" value={`${fmt(v.oscillation_rate_hz, 1)} Hz`} hint="Median within-note pitch oscillation (gamaka/vibrato) rate" />
          <Stat label="Oscillation extent" value={`${fmt(v.oscillation_extent_cents, 1)} ¢`} />
          <Stat label="Range" value={`${fmt(v.range_semitones, 1)} st`} hint="5th–95th percentile pitch range" />
          <Stat label="Median register" value={`${fmt(v.median_register_semitones, 1)} st above Sa`} />
          <Stat label="Voiced" value={pct(v.voiced_ratio)} />
          <Stat label="Harmonicity" value={fmt(v.harmonicity)} />
        </div>
      </Group>

      <Group title="Core spectral" note="describes the sound">
        <div className="mb-2 grid grid-cols-3 gap-1.5">
          <Stat label="Loudness" value={`${fmt(c.loudness_mean_db, 1)} dB`} />
          <Stat label="Dynamics" value={`±${fmt(c.loudness_std_db, 1)} dB`} />
          <Stat label="Centroid" value={`${fmt(c.spectral_centroid_hz)} Hz`} />
          <Stat label="Roll-off" value={`${fmt(c.spectral_rolloff_hz)} Hz`} />
          <Stat label="Flatness" value={fmt(c.spectral_flatness, 4)} />
          <Stat label="ZCR" value={fmt(c.zero_crossing_rate, 3)} />
        </div>
        <Bars values={c.mfcc_mean.slice(1)} labels={c.mfcc_mean.slice(1).map((_, i) => i + 1)} />
        <p className="text-[11px] text-stone-500">MFCC 1–12 (timbre)</p>
      </Group>

      <Group title="Spatial" note="describes the recording">
        <div className="grid grid-cols-2 gap-1.5">
          <Stat label="Channels" value={s.channels === 2 ? "Stereo" : "Mono"} />
          <Stat label="L/R correlation" value={fmt(s.correlation, 3)} />
          <Stat label="Width (side/mid)" value={fmt(s.width, 3)} />
          <Stat label="Balance" value={`${fmt(s.balance_db, 2)} dB`} />
        </div>
        <p className="mt-2 text-[11px] text-stone-500">Recording-level metrics for quality control. They are not used for raga classification, because a model could learn the recording set-up instead of the raga.</p>
      </Group>
    </div>
  );
}
