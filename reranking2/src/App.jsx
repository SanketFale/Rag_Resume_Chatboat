import { useState, useRef, useEffect } from 'react'
import axios from 'axios'
import './App.css'

function App() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [files, setFiles] = useState([])
  const [loading, setLoading] = useState(false)
  const [uploading, setUploading] = useState(false)

  const messagesEndRef = useRef(null)
  const sessionId = "user-1"

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages])

  const handleFileChange = (e) => {
    setFiles(Array.from(e.target.files))
  }

  const handleUpload = async () => {
    if (files.length === 0) return alert("Select PDFs first")

    const formData = new FormData()
    files.forEach(file => formData.append("files", file))

    setUploading(true)

    try {
      const res = await axios.post("http://localhost:8000/upload-pdfs", formData)
      setMessages(prev => [...prev, { 
        role: "system", 
        content: res.data.message || "PDFs uploaded successfully" 
      }])
      setFiles([])
    } catch (err) {
      alert("Upload failed. Please try again.")
    }

    setUploading(false)
  }

  const sendMessage = async () => {
    if (!input.trim()) return

    const userMsg = { role: "user", content: input }
    setMessages(prev => [...prev, userMsg])

    setLoading(true)
    setInput("")

    try {
      const res = await axios.post("http://localhost:8000/chat", {
        question: input,
        session_id: sessionId
      })

      const botMsg = {
        role: "assistant",
        content: res.data.answer,
        sources: res.data.sources || []
      }

      setMessages(prev => [...prev, botMsg])

    } catch (err) {
      setMessages(prev => [
        ...prev,
        { role: "assistant", content: "Sorry, something went wrong. Please try again." }
      ])
    }

    setLoading(false)
  }

  return (
    <div className="app">
      {/* Header */}
      <header>
        <h1>📄 Multi-PDF RAG Chatbot</h1>
        <p className="subtitle">Ask anything about your uploaded PDFs</p>
      </header>

      {/* Upload Section */}
      <div className="upload-box">
        <input 
          type="file" 
          multiple 
          accept="application/pdf" 
          onChange={handleFileChange} 
        />
        <button onClick={handleUpload} disabled={uploading}>
          {uploading ? "Uploading..." : "Upload PDFs"}
        </button>
      </div>

      {/* Chat Area - ChatGPT Style */}
      <div className="chat-box">
        {messages.map((msg, i) => (
          <div key={i} className={`msg ${msg.role}`}>
            <div className="msg-content">{msg.content}</div>
            
            {msg.role === "assistant" && msg.sources && msg.sources.length > 0 && (
              <div className="sources">
                <strong>Sources:</strong> {msg.sources.join(", ")}
              </div>
            )}
          </div>
        ))}

        {loading && (
          <div className="msg assistant">
            Thinking<span className="dots">...</span>
          </div>
        )}

        <div ref={messagesEndRef}></div>
      </div>

      {/* Input Area */}
      <div className="input-box">
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask something about the PDFs..."
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              sendMessage()
            }
          }}
        />
        <button onClick={sendMessage} disabled={loading || !input.trim()}>
          Send
        </button>
      </div>
    </div>
  )
}

export default App