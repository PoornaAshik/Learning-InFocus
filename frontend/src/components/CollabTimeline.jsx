/**
 * CollabTimeline — area chart of collaboration score over time.
 * Reuses the same Recharts AreaChart pattern as the existing Attention Over Time chart.
 */
import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts'

const CollabTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null
  const pct = Math.round(payload[0].value * 100)
  return (
    <div className="bg-surface-card border border-surface-border rounded-lg px-3 py-2 text-xs">
      <p className="text-slate-400 mb-1">At {label}s</p>
      <p className="font-bold text-cyan-400">{pct}% collaboration</p>
    </div>
  )
}

export default function CollabTimeline({ timeline }) {
  const data = timeline.map((score, i) => ({ t: i, score }))

  return (
    <div className="card">
      <h2 className="text-base font-semibold text-white mb-1">Collaboration Over Time</h2>
      <p className="text-xs text-slate-500 mb-4">
        Average collaboration score across all pairs per second
      </p>
      <ResponsiveContainer width="100%" height={260}>
        <AreaChart data={data} margin={{ top: 5, right: 10, bottom: 5, left: -15 }}>
          <defs>
            <linearGradient id="collabGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%"  stopColor="#06b6d4" stopOpacity={0.3} />
              <stop offset="95%" stopColor="#06b6d4" stopOpacity={0.0} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
          <XAxis
            dataKey="t"
            tick={{ fill: '#94a3b8', fontSize: 11 }}
            tickFormatter={(v) => `${v}s`}
          />
          <YAxis
            tickFormatter={(v) => `${Math.round(v * 100)}%`}
            tick={{ fill: '#94a3b8', fontSize: 11 }}
            domain={[0, 1]}
          />
          <Tooltip content={<CollabTooltip />} />
          <Area
            type="monotone"
            dataKey="score"
            stroke="#06b6d4"
            strokeWidth={2}
            fill="url(#collabGrad)"
            dot={false}
            activeDot={{ r: 4, fill: '#06b6d4' }}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  )
}
