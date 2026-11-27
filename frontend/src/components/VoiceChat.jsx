import { useVoiceChat } from '../hooks/useVoiceChat.js'

const STATUS_LABELS = {
  connecting: 'Connecting',
  listening: 'Listening',
  thinking: 'Thinking',
  speaking: 'Speaking',
  disconnected: 'Disconnected',
  error: 'Error',
}

function VoiceChat({ enabled, threadId, userId, onTurn }) {
  const { status, error, heard, start, stop } = useVoiceChat({
    enabled,
    threadId,
    userId,
    onTurn,
  })

  if (!enabled) {
    return null
  }

  const live = status !== 'disconnected' && status !== 'error'

  return (
    <div className="voice-panel">
      <div className="voice-status" data-status={status}>
        <span className="voice-status-dot" aria-hidden="true" />
        <span>{STATUS_LABELS[status] || status}</span>
      </div>
      {heard ? <p className="voice-heard">Heard: {heard}</p> : null}
      {error ? <p className="voice-error">{error}</p> : null}
      <div className="voice-actions">
        <button
          type="button"
          className="voice-start"
          onClick={start}
          disabled={status === 'connecting' || live}
        >
          Start microphone
        </button>
        <button type="button" className="voice-stop" onClick={stop} disabled={!live}>
          Stop microphone
        </button>
      </div>
    </div>
  )
}

export default VoiceChat
