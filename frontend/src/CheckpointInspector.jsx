function formatJson(value) {
  if (value === undefined) {
    return '—'
  }
  try {
    return JSON.stringify(value, null, 2)
  } catch {
    return String(value)
  }
}

function InspectionSection({ title, value, open = false }) {
  return (
    <details className="admin-inspect-section" open={open || undefined}>
      <summary>{title}</summary>
      <pre className="admin-json">{formatJson(value)}</pre>
    </details>
  )
}

function CheckpointInspector({ checkpoint }) {
  if (!checkpoint) {
    return (
      <p className="admin-empty">Select a checkpoint to inspect its LangGraph state.</p>
    )
  }

  return (
    <div className="admin-inspect">
      <p className="admin-meta">
        Selected checkpoint · {checkpoint.checkpoint_id || '—'}
        {checkpoint.timestamp ? ` · ${checkpoint.timestamp}` : ''}
      </p>
      <InspectionSection title="Graph State" value={checkpoint.values} open />
      <InspectionSection title="Metadata" value={checkpoint.metadata} />
      <InspectionSection title="Next Nodes" value={checkpoint.next} />
      <InspectionSection
        title="Tasks / Interrupts"
        value={{
          tasks: checkpoint.tasks ?? [],
          interrupts: checkpoint.interrupts ?? [],
        }}
      />
      <InspectionSection title="Parent Checkpoint" value={checkpoint.parent_config} />
    </div>
  )
}

export default CheckpointInspector
