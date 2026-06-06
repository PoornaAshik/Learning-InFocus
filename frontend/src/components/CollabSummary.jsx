/**
 * CollabSummary — full collaboration analysis section.
 * Drop this below the Student Breakdown section wherever collab data is available.
 *
 * Props:
 *   collaboration  { pairs, collab_timeline, most_collaborative_pair }
 */
import { Users, TrendingUp, Star } from 'lucide-react'
import CollabPairCard from './CollabPairCard'
import CollabTimeline from './CollabTimeline'

export default function CollabSummary({ collaboration }) {
  const { pairs, collab_timeline, most_collaborative_pair } = collaboration

  const peakCollab = pairs.length > 0
    ? Math.max(...pairs.map((p) => p.collab_pct))
    : 0

  const mostCollabLabel = most_collaborative_pair
    ? `#${most_collaborative_pair[0]} & #${most_collaborative_pair[1]}`
    : '—'

  return (
    <div className="space-y-6">
      {/* Section header */}
      <div>
        <div className="flex items-center gap-2 mb-1">
          <h2 className="text-lg font-semibold text-white">Collaboration Analysis</h2>
          {pairs.length > 0 && (
            <span className="text-xs px-2 py-0.5 rounded-full bg-cyan-500/20 text-cyan-300 font-medium">
              {pairs.length} {pairs.length === 1 ? 'pair' : 'pairs'}
            </span>
          )}
        </div>
        <p className="text-xs text-slate-500">
          Rule-based gaze-geometry collaboration detection — no additional ML models
        </p>
      </div>

      {/* Summary stat cards */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="stat-card">
          <div className="flex items-center justify-between">
            <span className="text-xs text-slate-400">Most Collaborative Pair</span>
            <Star size={16} className="text-cyan-400" />
          </div>
          <p className="text-xl font-bold text-cyan-400 truncate">{mostCollabLabel}</p>
        </div>
        <div className="stat-card">
          <div className="flex items-center justify-between">
            <span className="text-xs text-slate-400">Peak Collaboration</span>
            <TrendingUp size={16} className="text-cyan-400" />
          </div>
          <p className="text-xl font-bold text-cyan-400">{peakCollab.toFixed(1)}%</p>
        </div>
        <div className="stat-card">
          <div className="flex items-center justify-between">
            <span className="text-xs text-slate-400">Pairs Detected</span>
            <Users size={16} className="text-cyan-400" />
          </div>
          <p className="text-xl font-bold text-cyan-400">{pairs.length}</p>
        </div>
      </div>

      {/* Collaboration timeline chart */}
      {collab_timeline.length > 0 && (
        <CollabTimeline timeline={collab_timeline} />
      )}

      {/* Per-pair cards */}
      {pairs.length === 0 ? (
        <div className="card border-dashed border-slate-700 text-center py-10">
          <Users size={32} className="text-slate-600 mx-auto mb-2" />
          <p className="text-slate-400 text-sm">No student pairs detected.</p>
          <p className="text-slate-600 text-xs mt-1">
            At least 2 tracked students are required for collaboration analysis.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {pairs.map((pair) => (
            <CollabPairCard
              key={`${pair.student_a}-${pair.student_b}`}
              pair={pair}
            />
          ))}
        </div>
      )}
    </div>
  )
}
