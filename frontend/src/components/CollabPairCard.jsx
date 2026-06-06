/**
 * CollabPairCard — shows collaboration stats for one (student A ↔ student B) pair.
 */
export default function CollabPairCard({ pair }) {
  const pct      = pair.collab_pct
  const isCollab = pair.is_collaborating

  return (
    <div className="card p-4 flex flex-col gap-3">
      {/* Header row */}
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <p className="font-semibold text-white text-sm">
          Student #{pair.student_a}&nbsp;↔&nbsp;Student #{pair.student_b}
        </p>
        <span
          className={`text-xs px-2 py-0.5 rounded-full font-medium shrink-0 ${
            isCollab
              ? 'bg-emerald-500/20 text-emerald-300'
              : 'bg-slate-500/20 text-slate-400'
          }`}
        >
          {isCollab ? 'COLLABORATING' : 'NOT COLLABORATING'}
        </span>
      </div>

      {/* Collaboration % progress bar */}
      <div>
        <div className="flex justify-between text-xs mb-1">
          <span className="text-slate-400">Collaboration</span>
          <span className="font-bold text-cyan-400">{pct}%</span>
        </div>
        <div className="h-1.5 bg-surface-border rounded-full overflow-hidden">
          <div
            className="h-full bg-cyan-500 rounded-full transition-all duration-300"
            style={{ width: `${pct}%` }}
          />
        </div>
      </div>

      {/* Frame count */}
      <p className="text-xs text-slate-500">{pair.total_pair_frames} frames together</p>
    </div>
  )
}
