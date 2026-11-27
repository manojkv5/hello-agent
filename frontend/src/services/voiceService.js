const API_BASE = 'http://localhost:8000'

export async function createVoiceSession({ threadId, userId }) {
  const response = await fetch(`${API_BASE}/voice/session`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ thread_id: threadId, user_id: userId }),
  })
  if (!response.ok) {
    const detail = await response.text()
    throw new Error(detail || `Voice session failed (${response.status})`)
  }
  return response.json()
}

export async function askChatAgent({ voiceSessionId, userId, name, arguments: args }) {
  const response = await fetch(`${API_BASE}/voice/ask_chat_agent`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      voice_session_id: voiceSessionId,
      user_id: userId,
      name,
      arguments: args,
    }),
  })
  if (!response.ok) {
    const detail = await response.text()
    throw new Error(detail || `ask_chat_agent failed (${response.status})`)
  }
  return response.json()
}
