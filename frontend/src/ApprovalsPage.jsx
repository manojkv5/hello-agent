import { useCallback, useEffect, useState } from 'react'
import { useCurrentUser } from './CurrentUserContext.jsx'
import HomeLink from './HomeLink.jsx'
import UserSelector from './UserSelector.jsx'
import './ApprovalsPage.css'

const API_BASE = 'http://localhost:8000'

function formatAmount(amount) {
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
  }).format(amount)
}

function formatActionDate(value) {
  if (!value) {
    return '—'
  }
  return new Date(value).toLocaleString()
}

function CheckCircleIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="approval-icon">
      <path
        fill="currentColor"
        d="M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20Zm-1.2 13.2-3.1-3.1 1.4-1.4 1.7 1.7 4.3-4.3 1.4 1.4-5.7 5.7Z"
      />
    </svg>
  )
}

function XCircleIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="approval-icon">
      <path
        fill="currentColor"
        d="M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20Zm3.3 13.3-1.4 1.4L12 13.4l-1.9 1.9-1.4-1.4 1.9-1.9-1.9-1.9 1.4-1.4 1.9 1.9 1.9-1.9 1.4 1.4-1.9 1.9 1.9 1.9Z"
      />
    </svg>
  )
}

function StatusPill({ status }) {
  const kind =
    status === 'APPROVED' ? 'approved' : status === 'REJECTED' ? 'rejected' : 'pending'
  return <span className={`status-pill ${kind}`}>{status}</span>
}

function ApprovalsPage() {
  const { userId, selectedUser } = useCurrentUser()
  const role = selectedUser?.role
  const canReview = role === 'APPROVER' || role === 'ADMIN'
  const [pending, setPending] = useState([])
  const [history, setHistory] = useState([])
  const [myOrders, setMyOrders] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [decidingId, setDecidingId] = useState('')

  const loadReviewerData = useCallback(async () => {
    const [pendingResponse, historyResponse] = await Promise.all([
      fetch(`${API_BASE}/approvals/pending?user_id=${encodeURIComponent(userId)}`),
      fetch(`${API_BASE}/approvals/history?user_id=${encodeURIComponent(userId)}`),
    ])
    if (!pendingResponse.ok || !historyResponse.ok) {
      throw new Error('Could not load approvals')
    }
    setPending(await pendingResponse.json())
    setHistory(await historyResponse.json())
  }, [userId])

  const loadEmployeeData = useCallback(async () => {
    const response = await fetch(
      `${API_BASE}/approvals/my-orders?user_id=${encodeURIComponent(userId)}`,
    )
    if (!response.ok) {
      throw new Error('Could not load orders')
    }
    setMyOrders(await response.json())
  }, [userId])

  useEffect(() => {
    if (!userId || !role) {
      return
    }

    let cancelled = false
    setLoading(true)
    setError('')
    const loader = canReview ? loadReviewerData : loadEmployeeData
    loader()
      .catch(() => {
        if (!cancelled) {
          setError('Could not load approval data. Is the API running?')
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false)
        }
      })

    return () => {
      cancelled = true
    }
  }, [userId, role, canReview, loadReviewerData, loadEmployeeData])

  async function submitDecision(approvalId, decision) {
    if (decidingId) {
      return
    }
    setDecidingId(approvalId)
    setError('')
    try {
      const response = await fetch(`${API_BASE}/approvals/${approvalId}/decision`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_id: userId, decision }),
      })
      if (!response.ok) {
        throw new Error(`Request failed with status ${response.status}`)
      }
      await loadReviewerData()
    } catch {
      setError('Could not save that decision. Try again.')
    } finally {
      setDecidingId('')
    }
  }

  return (
    <div className="approvals-page">
      <header className="approvals-header">
        <div className="page-header-bar">
          <HomeLink />
          <UserSelector />
        </div>
        <h1>Approvals</h1>
        <p>
          {canReview
            ? 'Review pending purchase orders. Decisions are stored in PostgreSQL.'
            : 'Track purchase orders you have submitted.'}
        </p>
      </header>

      {loading && <p className="approvals-empty">Loading...</p>}
      {error && <p className="approvals-error">{error}</p>}

      {canReview && !loading && (
        <>
          <section className="approvals-section">
            <h2>Pending Approvals</h2>
            {pending.length === 0 ? (
              <p className="approvals-empty">No pending approvals.</p>
            ) : (
              <div className="approvals-table-wrap">
                <table className="approvals-table">
                  <thead>
                    <tr>
                      <th>Order ID</th>
                      <th>Description</th>
                      <th>Amount</th>
                      <th>Employee</th>
                      <th>Requested Date</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {pending.map((item) => (
                      <tr key={item.approval_id}>
                        <td>{item.order_id}</td>
                        <td>{item.description}</td>
                        <td>{formatAmount(item.amount)}</td>
                        <td>{item.employee_name}</td>
                        <td>{formatActionDate(item.requested_at)}</td>
                        <td>
                          <div className="approval-actions">
                            <button
                              type="button"
                              className="approval-action approve"
                              aria-label={`Approve ${item.order_id}`}
                              disabled={Boolean(decidingId)}
                              onClick={() => submitDecision(item.approval_id, 'APPROVED')}
                            >
                              <CheckCircleIcon />
                            </button>
                            <button
                              type="button"
                              className="approval-action reject"
                              aria-label={`Reject ${item.order_id}`}
                              disabled={Boolean(decidingId)}
                              onClick={() => submitDecision(item.approval_id, 'REJECTED')}
                            >
                              <XCircleIcon />
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section className="approvals-section">
            <h2>Approval History</h2>
            {history.length === 0 ? (
              <p className="approvals-empty">No approval history yet.</p>
            ) : (
              <div className="approvals-table-wrap">
                <table className="approvals-table">
                  <thead>
                    <tr>
                      <th>Order ID</th>
                      <th>Description</th>
                      <th>Amount</th>
                      <th>Employee</th>
                      <th>Approver</th>
                      <th>Decision</th>
                      <th>Decision Date</th>
                    </tr>
                  </thead>
                  <tbody>
                    {history.map((item) => (
                      <tr key={item.approval_id}>
                        <td>{item.order_id}</td>
                        <td>{item.description}</td>
                        <td>{formatAmount(item.amount)}</td>
                        <td>{item.employee_name}</td>
                        <td>{item.approver_name || '—'}</td>
                        <td>
                          <StatusPill status={item.status} />
                        </td>
                        <td>{formatActionDate(item.decided_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}

      {!canReview && !loading && (
        <section className="approvals-section">
          <h2>My Orders</h2>
          {myOrders.length === 0 ? (
            <p className="approvals-empty">You have not submitted any purchase orders yet.</p>
          ) : (
            <div className="approvals-table-wrap">
              <table className="approvals-table">
                <thead>
                  <tr>
                    <th>Order ID</th>
                    <th>Description</th>
                    <th>Amount</th>
                    <th>Status</th>
                    <th>Requested Date</th>
                  </tr>
                </thead>
                <tbody>
                  {myOrders.map((item) => (
                    <tr key={item.approval_id}>
                      <td>{item.order_id}</td>
                      <td>{item.description}</td>
                      <td>{formatAmount(item.amount)}</td>
                      <td>
                        <StatusPill status={item.status} />
                      </td>
                      <td>{formatActionDate(item.requested_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}
    </div>
  )
}

export default ApprovalsPage
