import { BrowserRouter, Route, Routes } from 'react-router-dom'
import AdminThreadsPage from './AdminThreadsPage.jsx'
import ApprovalsPage from './ApprovalsPage.jsx'
import ChatPage from './ChatPage.jsx'
import { CurrentUserProvider } from './CurrentUserContext.jsx'
import HomePage from './HomePage.jsx'
import './App.css'

function App() {
  return (
    <BrowserRouter>
      <CurrentUserProvider>
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/chat" element={<ChatPage />} />
          <Route path="/approvals" element={<ApprovalsPage />} />
          <Route path="/admin" element={<AdminThreadsPage />} />
          <Route path="/admin/threads" element={<AdminThreadsPage />} />
        </Routes>
      </CurrentUserProvider>
    </BrowserRouter>
  )
}

export default App
