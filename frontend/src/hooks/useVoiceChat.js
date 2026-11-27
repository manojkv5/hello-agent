import { useCallback, useEffect, useRef, useState } from 'react'
import { askChatAgent, createVoiceSession } from '../services/voiceService.js'

function sendEvent(channel, payload) {
  if (channel?.readyState === 'open') {
    channel.send(JSON.stringify(payload))
  }
}

function functionCallsFromEvent(event) {
  const calls = []
  if (event?.type === 'response.function_call_arguments.done') {
    calls.push({
      name: event.name,
      call_id: event.call_id,
      arguments: event.arguments,
    })
  }
  const output = event?.response?.output
  if (event?.type === 'response.done' && Array.isArray(output)) {
    for (const item of output) {
      if (item?.type === 'function_call') {
        calls.push({
          name: item.name,
          call_id: item.call_id,
          arguments: item.arguments,
        })
      }
    }
  }
  return calls.filter((call) => call.name && call.call_id)
}

export function useVoiceChat({ enabled, threadId, userId, onTurn }) {
  const [status, setStatus] = useState('disconnected')
  const [error, setError] = useState('')
  const [heard, setHeard] = useState('')
  const resourcesRef = useRef({})
  const handledCallsRef = useRef(new Set())
  const onTurnRef = useRef(onTurn)
  onTurnRef.current = onTurn

  const cleanup = useCallback(() => {
    const res = resourcesRef.current
    resourcesRef.current = {}
    handledCallsRef.current = new Set()
    try {
      res.dataChannel?.close()
    } catch {
      /* ignore */
    }
    try {
      res.peer?.close()
    } catch {
      /* ignore */
    }
    for (const track of res.micTracks || []) {
      try {
        track.stop()
      } catch {
        /* ignore */
      }
    }
    if (res.audioEl) {
      res.audioEl.pause()
      res.audioEl.srcObject = null
      res.audioEl.remove()
    }
  }, [])

  const stop = useCallback(() => {
    cleanup()
    setHeard('')
    setStatus('disconnected')
  }, [cleanup])

  const handleRealtimeEvent = useCallback(async (event, dataChannel) => {
    const type = event?.type
    if (type === 'error') {
      setError(event.error?.message || 'Realtime session error')
      setStatus('error')
      return
    }
    if (type === 'input_audio_buffer.speech_started') {
      const audioEl = resourcesRef.current.audioEl
      if (audioEl) {
        audioEl.pause()
      }
      setStatus('listening')
      return
    }
    if (type === 'input_audio_buffer.speech_stopped') {
      setStatus('thinking')
      return
    }
    if (
      type === 'conversation.item.input_audio_transcription.completed' ||
      type === 'conversation.item.input_audio_transcription.done'
    ) {
      const transcript = event.transcript || event.item?.content?.[0]?.transcript
      if (transcript) {
        setHeard(transcript)
      }
      return
    }
    if (
      type === 'response.output_audio.delta' ||
      type === 'response.output_audio_transcript.delta'
    ) {
      setStatus('speaking')
    }
    if (type === 'response.done' && event.response?.status === 'cancelled') {
      setStatus('listening')
    }

    const calls = functionCallsFromEvent(event)
    for (const call of calls) {
      if (handledCallsRef.current.has(call.call_id)) {
        continue
      }
      handledCallsRef.current.add(call.call_id)
      setStatus('thinking')
      const session = resourcesRef.current.session
      if (!session) {
        continue
      }
      try {
        const result = await askChatAgent({
          voiceSessionId: session.voice_session_id,
          userId,
          name: call.name,
          arguments: call.arguments,
        })
        sendEvent(dataChannel, {
          type: 'conversation.item.create',
          item: {
            type: 'function_call_output',
            call_id: call.call_id,
            output: JSON.stringify({
              answer: result.ok
                ? result.answer
                : result.error || 'The Chat agent could not answer.',
            }),
          },
        })
        sendEvent(dataChannel, {
          type: 'response.create',
          response: { output_modalities: ['audio'], tool_choice: 'none' },
        })
        if (result.ok && result.question && result.answer) {
          onTurnRef.current?.({
            question: result.question,
            answer: result.answer,
            threadId: result.thread_id,
          })
        }
      } catch (exc) {
        sendEvent(dataChannel, {
          type: 'conversation.item.create',
          item: {
            type: 'function_call_output',
            call_id: call.call_id,
            output: JSON.stringify({
              error: 'The Chat agent could not answer. Please try again.',
            }),
          },
        })
        sendEvent(dataChannel, {
          type: 'response.create',
          response: { output_modalities: ['audio'], tool_choice: 'none' },
        })
        setError(exc.message || 'Voice function call failed')
        setStatus('error')
      }
    }

    if (type === 'response.done' && !calls.length) {
      setStatus('listening')
    }
  }, [userId])

  const start = useCallback(async () => {
    cleanup()
    setError('')
    setHeard('')
    setStatus('connecting')
    try {
      const session = await createVoiceSession({ threadId, userId })
      const ephemeralKey = session.client_secret
      if (!ephemeralKey) {
        throw new Error('Voice session did not return a client secret.')
      }

      const peer = new RTCPeerConnection()
      const audioEl = document.createElement('audio')
      audioEl.autoplay = true
      peer.ontrack = (event) => {
        audioEl.srcObject = event.streams[0]
        audioEl.play().catch(() => {})
      }

      const mic = await navigator.mediaDevices.getUserMedia({ audio: true })
      const micTracks = mic.getTracks()
      for (const track of micTracks) {
        peer.addTrack(track, mic)
      }

      const dataChannel = peer.createDataChannel('oai-events')
      resourcesRef.current = {
        session,
        peer,
        audioEl,
        micTracks,
        dataChannel,
      }

      dataChannel.addEventListener('open', () => {
        setStatus('listening')
      })
      dataChannel.addEventListener('message', (event) => {
        try {
          const payload = JSON.parse(event.data)
          handleRealtimeEvent(payload, dataChannel)
        } catch {
          /* ignore malformed events */
        }
      })

      const offer = await peer.createOffer()
      await peer.setLocalDescription(offer)
      const sdpResponse = await fetch(
        session.realtime_calls_url || 'https://api.openai.com/v1/realtime/calls',
        {
          method: 'POST',
          body: offer.sdp,
          headers: {
            Authorization: `Bearer ${ephemeralKey}`,
            'Content-Type': 'application/sdp',
          },
        },
      )
      if (!sdpResponse.ok) {
        throw new Error(`Realtime WebRTC handshake failed (${sdpResponse.status})`)
      }
      const answer = { type: 'answer', sdp: await sdpResponse.text() }
      await peer.setRemoteDescription(answer)
    } catch (exc) {
      cleanup()
      setError(exc.message || 'Could not start voice chat')
      setStatus('error')
    }
  }, [cleanup, handleRealtimeEvent, threadId, userId])

  useEffect(() => {
    if (!enabled) {
      stop()
    }
  }, [enabled, stop])

  useEffect(() => () => cleanup(), [cleanup])

  return { status, error, heard, start, stop }
}
