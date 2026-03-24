import { useState } from 'react'
import axios from 'axios'

const API = 'http://localhost:8000'

export default function App() {
  const [file, setFile]         = useState(null)
  const [preview, setPreview]   = useState(null)
  const [result, setResult]     = useState(null)
  const [loading, setLoading]   = useState(false)
  const [error, setError]       = useState(null)
  const [wm, setWm]             = useState('')
  const [health, setHealth]     = useState(null)

  // Cek status server
  const checkHealth = async () => {
    try {
      const res = await axios.get(`${API}/health`)
      setHealth(res.data)
    } catch {
      setHealth({ status: 'error', message: 'Server tidak bisa diakses' })
    }
  }

  // Handle upload file
  const handleFile = (e) => {
    const f = e.target.files[0]
    if (!f) return
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setResult(null)
    setError(null)
  }

  // Handle embed watermark
  const handleEmbed = async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const form = new FormData()
      form.append('file', file)
      if (wm) form.append('watermark', wm)

      const res = await axios.post(`${API}/embed`, form, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
      setResult(res.data)
    } catch (e) {
      setError(e.response?.data?.error || 'Terjadi error')
    }
    setLoading(false)
  }

  // Download gambar watermarked
  const handleDownload = () => {
    if (!result?.watermarked) return
    const a = document.createElement('a')
    a.href = `data:image/png;base64,${result.watermarked}`
    a.download = 'watermarked.png'
    a.click()
  }

  return (
    <div style={{ maxWidth: 900, margin: '0 auto', padding: '2rem', fontFamily: 'sans-serif' }}>

      {/* Header */}
      <div style={{ textAlign: 'center', marginBottom: '2rem' }}>
        <h1 style={{ fontSize: '1.8rem', fontWeight: 700 }}>
          🔐 Watermark Embedding
        </h1>
        <p style={{ color: '#666' }}>
          Sisipkan invisible watermark ke dalam gambar menggunakan Deep Learning
        </p>
        <button onClick={checkHealth} style={btnStyle('#6c757d')}>
          Cek Status Server
        </button>
        {health && (
          <div style={{ marginTop: '0.5rem', fontSize: '0.85rem', color: health.status === 'ok' ? 'green' : 'red' }}>
            {health.status === 'ok'
              ? `✅ Server aktif | GPU: ${health.gpu} | Model: ${health.model}`
              : `❌ ${health.message}`}
          </div>
        )}
      </div>

      {/* Upload Section */}
      <div style={cardStyle}>
        <h2 style={{ fontSize: '1.1rem', marginBottom: '1rem' }}>1. Upload Gambar</h2>
        <input
          type="file"
          accept="image/*"
          onChange={handleFile}
          style={{ marginBottom: '1rem', display: 'block' }}
        />
        {preview && (
          <img src={preview} alt="preview"
            style={{ width: '100%', maxHeight: 300, objectFit: 'contain', borderRadius: 8 }}
          />
        )}
      </div>

      {/* Watermark Input */}
      <div style={cardStyle}>
        <h2 style={{ fontSize: '1.1rem', marginBottom: '0.5rem' }}>2. Watermark Bits (opsional)</h2>
        <p style={{ fontSize: '0.85rem', color: '#666', marginBottom: '0.5rem' }}>
          Kosongkan untuk generate otomatis, atau isi dengan string biner (contoh: 1010110...)
        </p>
        <input
          type="text"
          value={wm}
          onChange={e => setWm(e.target.value)}
          placeholder="Contoh: 1010101010... (64 bit) atau kosongkan"
          style={{ width: '100%', padding: '0.5rem', borderRadius: 6, border: '1px solid #ddd', boxSizing: 'border-box' }}
        />
      </div>

      {/* Embed Button */}
      <div style={{ textAlign: 'center', margin: '1.5rem 0' }}>
        <button
          onClick={handleEmbed}
          disabled={!file || loading}
          style={btnStyle(loading ? '#aaa' : '#0066cc')}
        >
          {loading ? '⏳ Memproses...' : '🔐 Embed Watermark'}
        </button>
      </div>

      {/* Error */}
      {error && (
        <div style={{ background: '#fff0f0', border: '1px solid #ffcccc', borderRadius: 8, padding: '1rem', marginBottom: '1rem', color: 'red' }}>
          ❌ {error}
        </div>
      )}

      {/* Result */}
      {result?.success && (
        <div style={cardStyle}>
          <h2 style={{ fontSize: '1.1rem', marginBottom: '1rem' }}>3. Hasil</h2>

          {/* PSNR info */}
          <div style={{
            background: result.psnr > 35 ? '#f0fff4' : '#fffbf0',
            border: `1px solid ${result.psnr > 35 ? '#86efac' : '#fcd34d'}`,
            borderRadius: 8, padding: '0.75rem', marginBottom: '1rem'
          }}>
            <strong>{result.message}</strong>
          </div>

          {/* Gambar sebelum vs sesudah */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '1rem', marginBottom: '1rem' }}>
            <div style={{ textAlign: 'center' }}>
              <p style={{ fontSize: '0.85rem', fontWeight: 600, marginBottom: '0.5rem' }}>Original</p>
              <img src={`data:image/png;base64,${result.original}`} alt="original"
                style={{ width: '100%', borderRadius: 8 }} />
            </div>
            <div style={{ textAlign: 'center' }}>
              <p style={{ fontSize: '0.85rem', fontWeight: 600, marginBottom: '0.5rem' }}>Watermarked</p>
              <img src={`data:image/png;base64,${result.watermarked}`} alt="watermarked"
                style={{ width: '100%', borderRadius: 8 }} />
            </div>
            <div style={{ textAlign: 'center' }}>
              <p style={{ fontSize: '0.85rem', fontWeight: 600, marginBottom: '0.5rem' }}>Attention Map</p>
              <img src={`data:image/png;base64,${result.attention_map}`} alt="attention"
                style={{ width: '100%', borderRadius: 8 }} />
            </div>
          </div>

          {/* Watermark bits */}
          <div style={{ background: '#f8f9fa', borderRadius: 8, padding: '0.75rem', marginBottom: '1rem' }}>
            <p style={{ fontSize: '0.85rem', fontWeight: 600, marginBottom: '0.25rem' }}>Watermark Bits (64 bit):</p>
            <p style={{ fontFamily: 'monospace', fontSize: '0.75rem', wordBreak: 'break-all', color: '#333' }}>
              {result.watermark_bits.join('')}
            </p>
            <p style={{ fontSize: '0.75rem', color: '#666', marginTop: '0.25rem' }}>
              ⚠️ Simpan bits ini untuk verifikasi tamper detection nanti!
            </p>
          </div>

          {/* Download button */}
          <button onClick={handleDownload} style={btnStyle('#198754')}>
            ⬇️ Download Gambar Watermarked
          </button>
        </div>
      )}
    </div>
  )
}

// ── Styles ────────────────────────────────────────────
const cardStyle = {
  background: '#fff',
  border: '1px solid #e0e0e0',
  borderRadius: 12,
  padding: '1.5rem',
  marginBottom: '1rem',
  boxShadow: '0 1px 4px rgba(0,0,0,0.06)'
}

const btnStyle = (bg) => ({
  background: bg,
  color: '#fff',
  border: 'none',
  borderRadius: 8,
  padding: '0.6rem 1.5rem',
  fontSize: '1rem',
  cursor: 'pointer',
  margin: '0.25rem'
})