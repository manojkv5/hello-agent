import { Link } from 'react-router-dom'

function HomeIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="home-icon">
      <path
        fill="currentColor"
        d="M12 3 3 11h2v9h6v-6h2v6h6v-9h2L12 3Z"
      />
    </svg>
  )
}

function HomeLink() {
  return (
    <Link to="/" className="home-link" aria-label="Home">
      <HomeIcon />
      Home
    </Link>
  )
}

export default HomeLink
