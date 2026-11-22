import { useCurrentUser } from './CurrentUserContext.jsx'

function UserSelector() {
  const { users, userId, loadError, setUserId } = useCurrentUser()

  return (
    <label className="user-selector">
      <span>User</span>
      <select
        aria-label="Current user"
        value={userId}
        onChange={(event) => setUserId(event.target.value)}
        disabled={users.length === 0}
      >
        {users.map((user) => (
          <option key={user.user_id} value={user.user_id}>
            {user.full_name} ({user.role})
          </option>
        ))}
      </select>
      {loadError && <span className="user-selector-error">{loadError}</span>}
    </label>
  )
}

export default UserSelector
