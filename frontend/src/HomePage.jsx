import { Link } from 'react-router-dom'
import './HomePage.css'

function ChatIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="home-card-icon">
      <path
        fill="currentColor"
        d="M4 4h16a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H8l-4 4v-4H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2Zm2 4v2h12V8H6Zm0 4v2h8v-2H6Z"
      />
    </svg>
  )
}

function ClipboardIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="home-card-icon">
      <path
        fill="currentColor"
        d="M9 3h6a2 2 0 0 1 2 2h1a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h1a2 2 0 0 1 2-2Zm0 2v1h6V5H9Zm-1 5 1.5 1.5L13.5 8 15 9.5l-5.5 5.5L6 11.5 8 9.5Z"
      />
    </svg>
  )
}

function GearIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="home-card-icon">
      <path
        fill="currentColor"
        d="M19.14 12.94c.04-.31.06-.63.06-.94s-.02-.63-.06-.94l2.03-1.58a.5.5 0 0 0 .12-.64l-1.92-3.32a.5.5 0 0 0-.61-.22l-2.39.96a7.03 7.03 0 0 0-1.63-.94L14.5 2.5a.5.5 0 0 0-.5-.5h-4a.5.5 0 0 0-.5.5l-.36 2.54c-.59.22-1.14.54-1.63.94l-2.39-.96a.5.5 0 0 0-.61.22L2.59 8.56a.5.5 0 0 0 .12.64L4.74 10.78c-.04.31-.06.63-.06.94s.02.63.06.94L2.71 14.24a.5.5 0 0 0-.12.64l1.92 3.32c.13.23.4.32.61.22l2.39-.96c.49.4 1.04.72 1.63.94l.36 2.54c.05.27.26.46.5.46h4c.24 0 .45-.19.5-.46l.36-2.54c.59-.22 1.14-.54 1.63-.94l2.39.96c.23.1.48.01.61-.22l1.92-3.32a.5.5 0 0 0-.12-.64l-2.03-1.58ZM12 15.5A3.5 3.5 0 1 1 12 8.5a3.5 3.5 0 0 1 0 7Z"
      />
    </svg>
  )
}

function HomePage() {
  return (
    <div className="home-page">
      <header className="home-header">
        <h1>Welcome to Hello Agent</h1>
        <p>Your AI-powered assistant and purchase order approval system.</p>
      </header>
      <nav className="home-cards" aria-label="Main sections">
        <Link to="/chat" className="home-card">
          <ChatIcon />
          <span className="home-card-title">Chat</span>
          <span className="home-card-copy">Interact with your AI Agent</span>
        </Link>
        <Link to="/approvals" className="home-card">
          <ClipboardIcon />
          <span className="home-card-title">Order Approvals</span>
          <span className="home-card-copy">Review and approve pending purchase orders</span>
        </Link>
        <Link to="/admin" className="home-card">
          <GearIcon />
          <span className="home-card-title">Admin</span>
          <span className="home-card-copy">Inspect LangGraph checkpoint threads</span>
        </Link>
      </nav>
    </div>
  )
}

export default HomePage
