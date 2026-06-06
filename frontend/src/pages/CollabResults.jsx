/**
 * CollabResults — full-page view for results from /analyze-collaboration.
 *
 * Reached by navigating with router state:
 *   navigate('/collab-results', { state: { data: responseJSON } })
 *
 * Falls back to sessionStorage['collab_result_latest'] on page refresh.
 */
import { useLocation, useNavigate } from 'react-router-dom'
import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip,
  ResponsiveContainer,
} from 'recharts'
import {
  ArrowLeft, Users, Clock, Brain, CheckCircle, AlertTriangle, Moon, User,
} from 'lucide-react'
import CollabSummary from '../components/CollabSummary'

// ── Shared tooltip styles (matching Results.jsx) ─────────────────────────────

const AreaTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null
  const pct = Math.round(payload[0].value * 100)
  return (
    <div className="bg-surface-card border border-surface-border rounded-lg px-3 py-2 text-xs">
      <p className="text-slate-400 mb-1">At {label}s</p>
      <p className={`font-bold ${pct >= 60 ? 'text-emerald-400' : pct >= 35 ? 'text-amber-400' : 'text-red-400'}`}>
        {pct}% attentive
      </p>
    </div>
  )
}

// ── Per-student card (identical layout to Results.jsx StudentCard) ───────────

function StudentCard({ student }) {
  const pct      = student.attention_pct
  const color    = pct >= 70 ? 'text-emerald-400' : pct >= 45 ? 'text-amber-400' : 'text-red-400'
  const barColor = pct >= 70 ? 'bg-emerald-400'   : pct >= 45 ? 'bg-amber-400'   : 'bg-red-400'
  const badgeCls = student.dominant_behavior === 'Attentive'
    ? 'bg-emerald-500/20 text-emerald-300'
    : student.dominant_behavior === 'Sleeping'
      ? 'bg-slate-500/20 text-slate-300'
      : 'bg-amber-500/20 text-amber-300'

  return (
    <div className="card flex flex-col items-center text-center p-4 gap-2">
      <div className="w-20 h-20 rounded-full overflow-hidden border-2 border-surface-border flex-shrink-0 bg-surface flex items-center justify-center">
        {student.photo_url ? (
          <img src={student.photo_url} alt={`Student ${student.track_id}`} className="w-full h-full object-cover" />
        ) : (
          <User size={32} className="text-slate-500" />
        )}
      </div>

      <div>
        <p className="font-semibold text-white text-sm">Student #{student.track_id}</p>
        <span className={`text-xs px-2 py-0.5 rounded-full font-medium mt-1 inline-block ${badgeCls}`}>
          {student.dominant_behavior}
        </span>
      </div>

      <div className="w-full">
        <div className="flex justify-between text-xs mb-1">
          <span className="text-slate-400">Attention</span>
          <span className={`font-bold ${color}`}>{pct}%</span>
        </div>
        <div className="h-1.5 bg-surface-border rounded-full overflow-hidden">
          <div className={`h-full ${barColor} rounded-full`} style={{ width: `${pct}%` }} />
        </div>
      </div>

      <div className="w-full grid grid-cols-3 gap-1 text-xs">
        <div className="bg-surface rounded p-1.5">
          <p className="text-slate-400">Frames</p>
          <p className="font-semibold text-slate-200">{student.total_frames}</p>
        </div>
        <div className="bg-surface rounded p-1.5">
          <p className="text-slate-400">Distracts</p>
          <p className="font-semibold text-amber-400">{student.distraction_events}</p>
        </div>
        <div className="bg-surface rounded p-1.5">
          <p className="text-slate-400">Sleeping</p>
          <p className="font-semibold text-slate-400">{student.sleeping_frames}</p>
        </div>
      </div>
    </div>
  )
}

// ── Page ──────────────────────────────────────────────────────────────────────

export default function CollabResults() {
  const location = useLocation()
  const navigate = useNavigate()

  // Primary: router state (set by Upload.jsx on navigation)
  // Fallback: sessionStorage for page refresh
  let data = location.state?.data ?? null
  if (!data) {
    try {
      const stored = sessionStorage.getItem('collab_result_latest')
      if (stored) data = JSON.parse(stored)
    } catch {
      data = null
    }
  }

  if (!data) {
    return (
      <div className="p-8 max-w-lg mx-auto">
        <div className="card border-red-500/30 bg-red-500/10 text-red-300 text-sm">
          No collaboration results found. Please upload a video using the
          &ldquo;Upload + Collaboration Analysis&rdquo; button.
        </div>
        <button
          onClick={() => navigate('/upload')}
          className="mt-4 flex items-center gap-1.5 text-sm text-slate-400 hover:text-slate-200 transition-colors"
        >
          <ArrowLeft size={16} /> Back to Upload
        </button>
      </div>
    )
  }

  const { students, total_frames, duration_seconds, attention_timeline, collaboration } = data

  // Aggregate attention stats from students
  const totalStudents   = students.length
  const attentiveCount  = students.filter((s) => s.is_attentive).length
  const attentivePct    = totalStudents > 0 ? Math.round((attentiveCount / totalStudents) * 100) : 0
  const scorePct        = attentivePct
  const scoreColor      = scorePct >= 70 ? 'text-emerald-400' : scorePct >= 45 ? 'text-amber-400' : 'text-red-400'
  const scoreLabel      = scorePct >= 70 ? 'Good'             : scorePct >= 45 ? 'Moderate'       : 'Poor'

  const lineData = attention_timeline.map((score, i) => ({ t: i, score }))

  return (
    <div className="p-8 space-y-8">
      {/* Header */}
      <div>
        <button
          onClick={() => navigate('/upload')}
          className="flex items-center gap-1.5 text-sm text-slate-400 hover:text-slate-200 mb-3 transition-colors"
        >
          <ArrowLeft size={16} /> Back to Upload
        </button>
        <h1 className="text-2xl font-bold text-white">Attention + Collaboration Analysis</h1>
        <p className="text-slate-400 text-sm mt-0.5">
          Direct analysis — results not stored in the database
        </p>
      </div>

      {/* Overall score banner */}
      <div className="card flex flex-col sm:flex-row items-center gap-6 py-6">
        <div className="text-center sm:text-left">
          <p className="text-xs text-slate-400 uppercase tracking-wider mb-1">Overall Attention</p>
          <p className={`text-6xl font-black ${scoreColor}`}>{scorePct}%</p>
          <p className={`text-sm font-semibold mt-1 ${scoreColor}`}>{scoreLabel} class engagement</p>
        </div>
        <div className="flex-1 grid grid-cols-3 gap-4 w-full">
          {[
            { label: 'Attentive',         pct: attentivePct,       color: 'text-emerald-400', bg: 'bg-emerald-400', icon: CheckCircle   },
            { label: 'Distracted',        pct: 100 - attentivePct, color: 'text-amber-400',   bg: 'bg-amber-400',   icon: AlertTriangle },
            { label: 'Sleeping / Absent', pct: students.length > 0 ? Math.round(students.filter(s => s.dominant_behavior === 'Sleeping').length / students.length * 100) : 0, color: 'text-slate-400', bg: 'bg-slate-400', icon: Moon },
          ].map(({ label, pct, color, bg, icon: Icon }) => (
            <div key={label} className="bg-surface rounded-xl p-4 text-center">
              <Icon size={18} className={`${color} mx-auto mb-2`} />
              <p className={`text-2xl font-bold ${color}`}>{pct}%</p>
              <p className="text-xs text-slate-500 mt-0.5">{label}</p>
              <div className="mt-2 h-1 bg-surface-border rounded-full overflow-hidden">
                <div className={`h-full ${bg} rounded-full`} style={{ width: `${pct}%` }} />
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Stat chips */}
      <div className="grid grid-cols-2 xl:grid-cols-4 gap-4">
        {[
          { label: 'Frames Analysed',  value: total_frames,                                                icon: Clock,  color: 'text-blue-400'    },
          { label: 'Duration',         value: duration_seconds ? `${Math.round(duration_seconds)}s` : '—', icon: Users,  color: 'text-slate-300'   },
          { label: 'Students Tracked', value: totalStudents,                                               icon: Brain,  color: 'text-violet-400'  },
          { label: 'Pairs Detected',   value: collaboration.pairs.length,                                  icon: Users,  color: 'text-cyan-400'    },
        ].map(({ label, value, icon: Icon, color }) => (
          <div key={label} className="stat-card">
            <div className="flex items-center justify-between">
              <span className="text-xs text-slate-400">{label}</span>
              <Icon size={16} className={color} />
            </div>
            <p className={`text-xl font-bold truncate ${color}`}>{value}</p>
          </div>
        ))}
      </div>

      {/* Attention over time */}
      {lineData.length > 0 && (
        <div className="card">
          <h2 className="text-base font-semibold text-white mb-1">Attention Over Time</h2>
          <p className="text-xs text-slate-500 mb-4">
            How attentive the class was at each point in the video
          </p>
          <ResponsiveContainer width="100%" height={260}>
            <AreaChart data={lineData} margin={{ top: 5, right: 10, bottom: 5, left: -15 }}>
              <defs>
                <linearGradient id="attGradCollab" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%"  stopColor="#6366f1" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#6366f1" stopOpacity={0.0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
              <XAxis dataKey="t" tick={{ fill: '#94a3b8', fontSize: 11 }} tickFormatter={(v) => `${v}s`} />
              <YAxis tickFormatter={(v) => `${Math.round(v * 100)}%`} tick={{ fill: '#94a3b8', fontSize: 11 }} domain={[0, 1]} />
              <RechartsTooltip content={<AreaTooltip />} />
              <Area type="monotone" dataKey="score" stroke="#6366f1" strokeWidth={2}
                fill="url(#attGradCollab)" dot={false} activeDot={{ r: 4, fill: '#6366f1' }} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* ── Student Breakdown ──────────────────────────────────────────────── */}
      <div>
        <div className="flex items-center gap-2 mb-1">
          <h2 className="text-lg font-semibold text-white">Student Breakdown</h2>
          {totalStudents > 0 && (
            <span className="text-xs px-2 py-0.5 rounded-full bg-primary-500/20 text-primary-300 font-medium">
              {totalStudents} tracked
            </span>
          )}
        </div>
        <p className="text-xs text-slate-500 mb-4">
          Individual attention stats per detected student (DeepSORT ID)
        </p>
        {students.length === 0 ? (
          <div className="card border-dashed border-slate-700 text-center py-10">
            <Users size={32} className="text-slate-600 mx-auto mb-2" />
            <p className="text-slate-400 text-sm">No students were detected in this video.</p>
          </div>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-4">
            {students.map((student) => (
              <StudentCard key={student.track_id} student={student} />
            ))}
          </div>
        )}
      </div>

      {/* ── Collaboration Analysis (only shown when data has .collaboration) ── */}
      {collaboration && <CollabSummary collaboration={collaboration} />}
    </div>
  )
}
