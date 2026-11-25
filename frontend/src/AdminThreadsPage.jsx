import { useEffect, useMemo, useState } from 'react'
import CheckpointInspector from './CheckpointInspector.jsx'
import HomeLink from './HomeLink.jsx'
import UserSelector from './UserSelector.jsx'
import './AdminThreadsPage.css'

const API_BASE = 'http://localhost:8000'

function agentLabel(agent) {
  if (agent === 'purchase_order') {
    return 'Purchase Order'
  }
  if (agent === 'approval') {
    return 'Approval'
  }
  if (agent === 'chat') {
    return 'Chat'
  }
  if (agent === 'rag') {
    return 'RAG'
  }
  return agent || 'Unknown'
}

function displayValue(value) {
  return value || '—'
}

function AdminThreadsPage() {
  const [threads, setThreads] = useState([])
  const [selectedId, setSelectedId] = useState('')
  const [detail, setDetail] = useState(null)
  const [listError, setListError] = useState('')
  const [detailError, setDetailError] = useState('')
  const [loadingList, setLoadingList] = useState(true)
  const [loadingDetail, setLoadingDetail] = useState(false)
  const [userFilter, setUserFilter] = useState('')
  const [agentFilter, setAgentFilter] = useState('')
  const [statusFilter, setStatusFilter] = useState('')
  const [search, setSearch] = useState('')
  const [selectedCheckpointId, setSelectedCheckpointId] = useState('')

  useEffect(() => {
    let cancelled = false

    async function loadThreads() {
      setLoadingList(true)
      try {
        const response = await fetch(`${API_BASE}/admin/threads`)
        if (!response.ok) {
          throw new Error(`Request failed with status ${response.status}`)
        }
        const data = await response.json()
        if (!cancelled) {
          setThreads(data)
          setListError('')
        }
      } catch {
        if (!cancelled) {
          setListError('Could not load threads. Is the API running?')
        }
      } finally {
        if (!cancelled) {
          setLoadingList(false)
        }
      }
    }

    loadThreads()
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!selectedId) {
      setDetail(null)
      setDetailError('')
      setSelectedCheckpointId('')
      return
    }

    let cancelled = false
    setLoadingDetail(true)
    setDetailError('')

    async function loadThread() {
      try {
        const response = await fetch(
          `${API_BASE}/admin/threads/${encodeURIComponent(selectedId)}`,
        )
        if (!response.ok) {
          throw new Error(`Request failed with status ${response.status}`)
        }
        const data = await response.json()
        if (!cancelled) {
          setDetail(data)
          setSelectedCheckpointId(data.checkpoints?.[0]?.checkpoint_id || '')
        }
      } catch {
        if (!cancelled) {
          setDetail(null)
          setDetailError('Could not load this thread.')
        }
      } finally {
        if (!cancelled) {
          setLoadingDetail(false)
        }
      }
    }

    loadThread()
    return () => {
      cancelled = true
    }
  }, [selectedId])

  const userOptions = useMemo(
    () => [...new Set(threads.map((thread) => thread.user_id).filter(Boolean))],
    [threads],
  )
  const statusOptions = useMemo(
    () => [...new Set(threads.map((thread) => thread.status).filter(Boolean))],
    [threads],
  )

  const visibleThreads = useMemo(() => {
    const needle = search.trim().toLowerCase()
    return threads.filter((thread) => {
      if (userFilter && thread.user_id !== userFilter) {
        return false
      }
      if (agentFilter && thread.agent_type !== agentFilter) {
        return false
      }
      if (statusFilter && thread.status !== statusFilter) {
        return false
      }
      if (!needle) {
        return true
      }
      const haystack = [
        thread.user_id,
        thread.agent_type,
        thread.thread_id,
        thread.conversation_id,
        thread.order_id,
        thread.approval_id,
        thread.status,
      ]
        .join(' ')
        .toLowerCase()
      return haystack.includes(needle)
    })
  }, [threads, userFilter, agentFilter, statusFilter, search])

  const selectedCheckpoint = useMemo(() => {
    const checkpoints = detail?.checkpoints || []
    if (!checkpoints.length) {
      return null
    }
    return (
      checkpoints.find((checkpoint) => checkpoint.checkpoint_id === selectedCheckpointId) ||
      checkpoints[0]
    )
  }, [detail, selectedCheckpointId])

  return (
    <div className="admin-page">
      <header className="admin-header">
        <div className="page-header-bar">
          <HomeLink />
          <UserSelector />
        </div>
        <h1>Admin Thread Explorer</h1>
        <p>
          Development inventory of actual chat, purchase-order, and approval threads.
          Purchase Order Agent rows appear only after that agent has saved a checkpoint.
          Read-only.
        </p>
      </header>

      <section className="admin-filters" aria-label="Thread filters">
        <label>
          Search
          <input
            type="search"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Thread, conversation, order, user..."
          />
        </label>
        <label>
          User ID
          <select value={userFilter} onChange={(event) => setUserFilter(event.target.value)}>
            <option value="">All users</option>
            {userOptions.map((userId) => (
              <option key={userId} value={userId}>
                {userId}
              </option>
            ))}
          </select>
        </label>
        <label>
          Agent type
          <select value={agentFilter} onChange={(event) => setAgentFilter(event.target.value)}>
            <option value="">All agents</option>
            <option value="chat">Chat</option>
            <option value="rag">RAG</option>
            <option value="purchase_order">Purchase Order</option>
            <option value="approval">Approval</option>
          </select>
        </label>
        <label>
          Status
          <select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}>
            <option value="">All statuses</option>
            {statusOptions.map((status) => (
              <option key={status} value={status}>
                {status}
              </option>
            ))}
          </select>
        </label>
      </section>

      {loadingList && <p className="admin-empty">Loading...</p>}
      {listError && <p className="admin-error">{listError}</p>}
      {!loadingList && !listError && visibleThreads.length === 0 && (
        <p className="admin-empty">No threads match the current filters.</p>
      )}

      {!loadingList && visibleThreads.length > 0 && (
        <div className="admin-table-wrap">
          <table className="admin-table">
            <thead>
              <tr>
                <th>User ID</th>
                <th>Agent Type</th>
                <th>Thread ID</th>
                <th>Conversation ID</th>
                <th>Order ID</th>
                <th>Approval ID</th>
                <th>Status</th>
                <th>Last Activity</th>
              </tr>
            </thead>
            <tbody>
              {visibleThreads.map((thread) => (
                <tr
                  key={thread.thread_id}
                  className={thread.thread_id === selectedId ? 'selected' : undefined}
                  onClick={() => setSelectedId(thread.thread_id)}
                >
                  <td>{displayValue(thread.user_id)}</td>
                  <td>{agentLabel(thread.agent_type)}</td>
                  <td className="admin-mono">{displayValue(thread.thread_id)}</td>
                  <td className="admin-mono">{displayValue(thread.conversation_id)}</td>
                  <td>{displayValue(thread.order_id)}</td>
                  <td className="admin-mono">{displayValue(thread.approval_id)}</td>
                  <td>{displayValue(thread.status)}</td>
                  <td>{displayValue(thread.last_activity)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <section className="admin-detail" aria-live="polite">
        {!selectedId && <p className="admin-empty">Select a thread to view checkpoint history.</p>}
        {loadingDetail && <p className="admin-empty">Loading thread...</p>}
        {detailError && <p className="admin-error">{detailError}</p>}
        {detail && !loadingDetail && (
          <>
            <h2>Thread detail</h2>
            <p className="admin-meta">
              {agentLabel(detail.agent_type)} · {detail.status}
              {detail.checkpoint_id ? ` · ${detail.checkpoint_id}` : ''}
            </p>
            {detail.checkpoint_status === 'not_started' && (
              <p className="admin-empty">
                Pending / Not Started. No Approval Agent checkpoints exist yet.
              </p>
            )}
            {detail.checkpoint_status === 'missing' && (
              <p className="admin-empty">No checkpoint records were found for this thread.</p>
            )}
            {detail.checkpoints?.length > 0 && (
              <div className="admin-table-wrap">
                <table className="admin-table">
                  <thead>
                    <tr>
                      <th>Checkpoint ID</th>
                      <th>Timestamp</th>
                      <th>Messages</th>
                    </tr>
                  </thead>
                  <tbody>
                    {detail.checkpoints.map((checkpoint, index) => (
                      <tr
                        key={checkpoint.checkpoint_id || `checkpoint-${index}`}
                        className={
                          (checkpoint.checkpoint_id || '') ===
                          (selectedCheckpoint?.checkpoint_id || '')
                            ? 'selected'
                            : undefined
                        }
                        onClick={() =>
                          setSelectedCheckpointId(checkpoint.checkpoint_id || '')
                        }
                      >
                        <td className="admin-mono">{displayValue(checkpoint.checkpoint_id)}</td>
                        <td>{displayValue(checkpoint.timestamp)}</td>
                        <td>{checkpoint.message_count}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {detail.checkpoints?.length > 0 && (
              <CheckpointInspector checkpoint={selectedCheckpoint} />
            )}
            {detail.messages?.length > 0 ? (
              detail.messages.map((message, index) => (
                <div
                  key={`${message.role}-${index}`}
                  className={`admin-bubble ${message.role}`}
                >
                  <span className="admin-role">
                    {message.role}
                    {message.name ? ` · ${message.name}` : ''}
                  </span>
                  <p>{message.text || '(empty)'}</p>
                  {message.tool_calls?.length > 0 && (
                    <ul className="admin-tool-calls">
                      {message.tool_calls.map((call, callIndex) => (
                        <li key={`${call.name}-${callIndex}`}>
                          {call.name}({JSON.stringify(call.args)})
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              ))
            ) : (
              detail.checkpoint_status === 'ready' && (
                <p className="admin-empty">This thread has no messages.</p>
              )
            )}
          </>
        )}
      </section>
    </div>
  )
}

export default AdminThreadsPage
