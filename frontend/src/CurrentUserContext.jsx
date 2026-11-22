import { createContext, useContext, useEffect, useMemo, useState } from 'react'

const API_BASE = 'http://localhost:8000'
const STORAGE_KEY = 'hello-agent-user-id'
const DEFAULT_USER_ID = 'john'

const CurrentUserContext = createContext(null)

function readStoredUserId() {
  try {
    return localStorage.getItem(STORAGE_KEY) || DEFAULT_USER_ID
  } catch {
    return DEFAULT_USER_ID
  }
}

export function CurrentUserProvider({ children }) {
  const [users, setUsers] = useState([])
  const [userId, setUserId] = useState(readStoredUserId)
  const [loadError, setLoadError] = useState('')

  useEffect(() => {
    let cancelled = false

    async function loadUsers() {
      try {
        const response = await fetch(`${API_BASE}/users`)
        if (!response.ok) {
          throw new Error(`Request failed with status ${response.status}`)
        }
        const data = await response.json()
        if (cancelled) {
          return
        }
        setUsers(data)
        setLoadError('')
        setUserId((current) => {
          const ids = data.map((user) => user.user_id)
          if (ids.includes(current)) {
            return current
          }
          if (ids.includes(DEFAULT_USER_ID)) {
            return DEFAULT_USER_ID
          }
          return ids[0] || DEFAULT_USER_ID
        })
      } catch {
        if (!cancelled) {
          setLoadError('Could not load users.')
        }
      }
    }

    loadUsers()
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, userId)
    } catch {
      /* ignore quota / private mode */
    }
  }, [userId])

  const selectedUser = useMemo(
    () => users.find((user) => user.user_id === userId) || null,
    [users, userId],
  )

  const value = useMemo(
    () => ({
      users,
      userId,
      selectedUser,
      loadError,
      setUserId,
    }),
    [users, userId, selectedUser, loadError],
  )

  return (
    <CurrentUserContext.Provider value={value}>
      {children}
    </CurrentUserContext.Provider>
  )
}

export function useCurrentUser() {
  const value = useContext(CurrentUserContext)
  if (!value) {
    throw new Error('useCurrentUser must be used within CurrentUserProvider')
  }
  return value
}
