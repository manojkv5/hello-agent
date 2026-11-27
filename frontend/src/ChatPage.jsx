import { useEffect, useRef, useState } from 'react'
import VoiceChat from './components/VoiceChat.jsx'
import { useCurrentUser } from './CurrentUserContext.jsx'
import HomeLink from './HomeLink.jsx'
import UserSelector from './UserSelector.jsx'
import './App.css'

const API_BASE = 'http://localhost:8000'

function ConfirmDialog({ title, message, confirmLabel, busy, onConfirm, onCancel }) {
  return (
    <div className="confirm-backdrop" role="presentation" onClick={onCancel}>
      <div
        className="confirm-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="confirm-title"
        onClick={(event) => event.stopPropagation()}
      >
        <h3 id="confirm-title">{title}</h3>
        <p>{message}</p>
        <div className="confirm-actions">
          <button type="button" className="confirm-cancel" onClick={onCancel} disabled={busy}>
            Cancel
          </button>
          <button type="button" className="confirm-delete" onClick={onConfirm} disabled={busy}>
            {busy ? 'Deleting...' : confirmLabel}
          </button>
        </div>
      </div>
    </div>
  )
}

function TrashIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="trash-icon">
      <path
        fill="currentColor"
        d="M9 3h6a1 1 0 0 1 1 1v1h4v2h-1v12a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V7H4V5h4V4a1 1 0 0 1 1-1Zm1 2v0h4V5h-4ZM8 7v12h8V7H8Zm2 2h2v8h-2V9Zm4 0h2v8h-2V9Z"
      />
    </svg>
  )
}

function ChatPage() {
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState([])
  const [loading, setLoading] = useState(false)
  const [threadId, setThreadId] = useState(() => crypto.randomUUID())
  const [conversations, setConversations] = useState([])
  const [historyError, setHistoryError] = useState('')
  const [pendingDelete, setPendingDelete] = useState(null)
  const [deleting, setDeleting] = useState(false)
  const abortRef = useRef(null)
  const [mode, setMode] = useState('text')
  const { userId } = useCurrentUser()

  function conversationsUrl(threadId) {
    const path =
      threadId == null
        ? `${API_BASE}/conversations`
        : `${API_BASE}/conversations/${threadId}`
    return `${path}?user_id=${encodeURIComponent(userId)}`
  }

  async function loadConversations() {
    if (!userId) {
      return
    }
    try {
      const response = await fetch(conversationsUrl())
      if (!response.ok) {
        throw new Error(`Request failed with status ${response.status}`)
      }
      const data = await response.json()
      setConversations(data)
      setHistoryError('')
    } catch {
      setHistoryError('Could not load conversation history. Is the API running?')
    }
  }

  useEffect(() => {
    loadConversations()
    handleNewChat()
  }, [userId])

  function cancelStream() {
    abortRef.current?.abort()
    abortRef.current = null
  }

  function handleNewChat() {
    cancelStream()
    setThreadId(crypto.randomUUID())
    setMessages([])
    setQuestion('')
    setLoading(false)
  }

  function handleVoiceTurn({ question: spoken, answer }) {
    if (!spoken || !answer) {
      return
    }
    setMessages((current) => {
      const last = current[current.length - 1]
      const prev = current[current.length - 2]
      if (
        last?.role === 'assistant' &&
        last.text === answer &&
        prev?.role === 'user' &&
        prev.text === spoken
      ) {
        return current
      }
      return [
        ...current,
        { role: 'user', text: spoken },
        { role: 'assistant', text: answer },
      ]
    })
    loadConversations()
  }

  function openDeleteConversation(event, selectedId) {
    event.stopPropagation()
    if (loading || deleting) {
      return
    }
    setPendingDelete({ type: 'one', threadId: selectedId })
  }

  function openClearAll() {
    if (loading || deleting || conversations.length === 0) {
      return
    }
    setPendingDelete({ type: 'all' })
  }

  async function confirmPendingDelete() {
    if (!pendingDelete || deleting) {
      return
    }

    setDeleting(true)
    try {
      if (pendingDelete.type === 'one') {
        const selectedId = pendingDelete.threadId
        const response = await fetch(conversationsUrl(selectedId), {
          method: 'DELETE',
        })
        if (response.status === 404) {
          throw new Error('Conversation not found')
        }
        if (response.status === 409) {
          setHistoryError(
            'This conversation is kept because it has a pending approval.',
          )
          setPendingDelete(null)
          return
        }
        if (!response.ok) {
          throw new Error(`Request failed with status ${response.status}`)
        }

        const remaining = conversations.filter(
          (conversation) => conversation.thread_id !== selectedId,
        )
        setConversations(remaining)
        setHistoryError('')
        setPendingDelete(null)

        if (selectedId === threadId) {
          if (remaining.length > 0) {
            await handleSelectConversation(remaining[0].thread_id)
          } else {
            handleNewChat()
          }
        }
        await loadConversations()
      } else {
        const response = await fetch(conversationsUrl(), {
          method: 'DELETE',
        })
        if (!response.ok) {
          throw new Error(`Request failed with status ${response.status}`)
        }
        const summary = await response.json()
        setPendingDelete(null)
        handleNewChat()
        await loadConversations()
        if (summary.protected_count > 0) {
          setHistoryError(
            `${summary.protected_count} conversation(s) kept because of a pending approval.`,
          )
        } else {
          setHistoryError('')
        }
      }
    } catch {
      setHistoryError(
        pendingDelete.type === 'all'
          ? 'Could not clear conversation history. Try again.'
          : 'Could not delete that conversation. Try again.',
      )
    } finally {
      setDeleting(false)
    }
  }

  async function handleSelectConversation(selectedId) {
    if (loading || selectedId === threadId) {
      return
    }
    cancelStream()

    try {
      const response = await fetch(conversationsUrl(selectedId))
      if (!response.ok) {
        throw new Error(`Request failed with status ${response.status}`)
      }
      const data = await response.json()
      setThreadId(selectedId)
      setMessages(data.messages ?? [])
      setQuestion('')
      setHistoryError('')
    } catch {
      setHistoryError('Could not load that conversation. Try again.')
    }
  }

  async function handleSend() {
    const text = question.trim()
    if (!text || loading) {
      return
    }

    cancelStream()
    const controller = new AbortController()
    abortRef.current = controller
    const currentThreadId = threadId

    setMessages((current) => [
      ...current,
      { role: 'user', text },
      { role: 'assistant', text: '', streaming: true },
    ])
    setQuestion('')
    setLoading(true)

    const applyAssistant = (updater) => {
      setMessages((current) => {
        const next = [...current]
        const last = next[next.length - 1]
        if (!last || last.role !== 'assistant') {
          return next
        }
        next[next.length - 1] = updater(last)
        return next
      })
    }

    try {
      const response = await fetch(`${API_BASE}/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: text,
          thread_id: currentThreadId,
          user_id: userId,
        }),
        signal: controller.signal,
      })
      if (!response.ok || !response.body) {
        throw new Error(`Request failed with status ${response.status}`)
      }

      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      while (true) {
        const { done, value } = await reader.read()
        if (done) {
          break
        }
        buffer += decoder.decode(value, { stream: true })
        const frames = buffer.split('\n\n')
        buffer = frames.pop() ?? ''
        for (const frame of frames) {
          for (const line of frame.split('\n')) {
            if (!line.startsWith('data:')) {
              continue
            }
            let event
            try {
              event = JSON.parse(line.slice(5).trim())
            } catch {
              continue
            }
            if (event.type === 'token') {
              applyAssistant((last) => ({
                ...last,
                text: `${last.text || ''}${event.text || ''}`,
              }))
            } else if (event.type === 'error') {
              applyAssistant((last) => ({
                ...last,
                text:
                  last.text ||
                  event.message ||
                  'Sorry, I could not complete that request.',
                streaming: false,
              }))
            } else if (event.type === 'complete') {
              applyAssistant((last) => ({ ...last, streaming: false }))
            }
          }
        }
      }
      applyAssistant((last) => ({ ...last, streaming: false }))
      await loadConversations()
    } catch (error) {
      if (error?.name === 'AbortError') {
        return
      }
      applyAssistant((last) => ({
        ...last,
        text:
          last.text ||
          'Sorry, I could not reach the agent. Make sure the API is running on port 8000, then try again.',
        streaming: false,
      }))
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null
      }
      setLoading(false)
    }
  }

  function handleKeyDown(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      handleSend()
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <h2>Conversation History</h2>
        <button
          type="button"
          className="new-chat-btn"
          onClick={handleNewChat}
          disabled={loading || deleting}
        >
          New Chat
        </button>
        {historyError && <p className="history-error">{historyError}</p>}
        {conversations.length === 0 && !historyError && (
          <p className="history-empty">No saved conversations yet.</p>
        )}
        <ul className="conversation-list">
          {conversations.map((conversation) => (
            <li key={conversation.thread_id} className="conversation-row">
              <button
                type="button"
                className={
                  conversation.thread_id === threadId
                    ? 'conversation-item active'
                    : 'conversation-item'
                }
                onClick={() => handleSelectConversation(conversation.thread_id)}
                disabled={loading || deleting}
              >
                {conversation.title}
              </button>
              <button
                type="button"
                className="conversation-delete"
                aria-label={`Delete ${conversation.title}`}
                onClick={(event) =>
                  openDeleteConversation(event, conversation.thread_id)
                }
                disabled={loading || deleting}
              >
                <TrashIcon />
              </button>
            </li>
          ))}
        </ul>
        <button
          type="button"
          className="clear-history-btn"
          onClick={openClearAll}
          disabled={loading || deleting || conversations.length === 0}
        >
          Clear all history
        </button>
      </aside>

      <div className="chat-app">
        <header className="chat-header">
          <div className="page-header-bar">
            <HomeLink />
            <UserSelector />
          </div>
          <h1>Hello Agent</h1>
          <p>Ask a question. The Python LangGraph API will reply.</p>
          <div className="mode-toggle" role="group" aria-label="Chat mode">
            <button
              type="button"
              className={mode === 'text' ? 'mode-btn active' : 'mode-btn'}
              onClick={() => setMode('text')}
            >
              Text
            </button>
            <button
              type="button"
              className={mode === 'voice' ? 'mode-btn active' : 'mode-btn'}
              onClick={() => setMode('voice')}
              disabled={loading || deleting}
            >
              Voice
            </button>
          </div>
        </header>

        <section className="chat-messages" aria-live="polite">
          {messages.length === 0 && !loading && (
            <p className="chat-empty">No messages yet. Type a question below.</p>
          )}
          {messages.map((message, index) => (
            <div
              key={`${message.role}-${index}`}
              className={`chat-bubble ${message.role}`}
            >
              <span className="chat-role">
                {message.role === 'user' ? 'You' : 'Agent'}
              </span>
              <p>{message.text}</p>
              {message.role === 'assistant' && message.cache_hit === true && (
                <p className="cache-used">(Used cache)</p>
              )}
            </div>
          ))}
          {loading && (
            <p className="chat-thinking">
              {messages[messages.length - 1]?.streaming
                ? 'Streaming...'
                : 'Thinking...'}
            </p>
          )}
        </section>

        {mode === 'voice' && (
          <VoiceChat
            key={threadId}
            enabled={mode === 'voice'}
            threadId={threadId}
            userId={userId}
            onTurn={handleVoiceTurn}
          />
        )}

        <form
          className="chat-form"
          onSubmit={(event) => {
            event.preventDefault()
            handleSend()
          }}
        >
          <input
            type="text"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask a question..."
            disabled={loading || deleting || mode === 'voice'}
            aria-label="Question"
          />
          <button type="submit" disabled={loading || deleting || mode === 'voice'}>
            Send
          </button>
        </form>
      </div>

      {pendingDelete?.type === 'one' && (
        <ConfirmDialog
          title="Delete conversation"
          message="This conversation will be permanently deleted."
          confirmLabel="Delete"
          busy={deleting}
          onConfirm={confirmPendingDelete}
          onCancel={() => {
            if (!deleting) {
              setPendingDelete(null)
            }
          }}
        />
      )}
      {pendingDelete?.type === 'all' && (
        <ConfirmDialog
          title="Clear all history"
          message="All conversations will be permanently deleted. This cannot be undone."
          confirmLabel="Clear all"
          busy={deleting}
          onConfirm={confirmPendingDelete}
          onCancel={() => {
            if (!deleting) {
              setPendingDelete(null)
            }
          }}
        />
      )}
    </div>
  )
}

export default ChatPage
