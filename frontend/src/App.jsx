import React, { useEffect, useRef, useState } from 'react'
import {
  AlertTriangle,
  BarChart3,
  BookOpen,
  Camera,
  CheckCircle2,
  Database,
  Image as ImageIcon,
  Loader2,
  RefreshCw,
  Search,
  Upload,
  X,
} from 'lucide-react'

const API_BASE = ''

function BrandMark() {
  return (
    <svg viewBox="0 0 36 36" className="h-9 w-9 shrink-0" aria-hidden="true">
      <polygon
        points="18,3 33,29 3,29"
        fill="#FFFFFF"
        stroke="#9E2A2B"
        strokeWidth="3.2"
        strokeLinejoin="round"
      />
      <polygon
        points="18,12 20,16.5 24.5,16.5 21,19.3 22.3,23.8 18,21 13.7,23.8 15,19.3 11.5,16.5 16,16.5"
        fill="none"
        stroke="#0B5D3B"
        strokeWidth="1.4"
      />
    </svg>
  )
}

function ConfidenceMeter({ value, isUncertain }) {
  const pct = Math.round((value || 0) * 1000) / 10
  const fillClass = isUncertain ? 'bg-ochre' : 'bg-cedar'

  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline justify-between text-xs">
        <span className="font-medium text-muted">
          Indice de confiance · <span className="font-arabic">نسبة الثقة</span>
        </span>
        <span className="font-mono text-sm font-semibold tabular-nums text-ink">
          {pct.toFixed(1)}%
        </span>
      </div>
      <div className="h-2 w-full bg-recessed rounded-sm overflow-hidden border border-hairline">
        <div
          className={`h-full transition-all duration-300 ${fillClass}`}
          style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
        />
      </div>
    </div>
  )
}

function EpochConvergenceChart({ epochs }) {
  if (!epochs || epochs.length === 0) return null

  const w = 680
  const h = 230
  const padL = 44
  const padR = 16
  const padT = 18
  const padB = 32
  const innerW = w - padL - padR
  const innerH = h - padT - padB

  const maxEp = epochs[epochs.length - 1].epoch || epochs.length
  const xPos = (ep) => padL + ((ep - 1) / Math.max(maxEp - 1, 1)) * innerW
  const yPos = (val) => padT + (1 - val) * innerH

  const buildPath = (key) =>
    epochs
      .map((d, i) => `${i === 0 ? 'M' : 'L'} ${xPos(d.epoch).toFixed(1)} ${yPos(d[key]).toFixed(1)}`)
      .join(' ')

  return (
    <div className="w-full overflow-x-auto">
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full min-w-[460px] h-auto select-none">
        {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => {
          const y = yPos(tick)
          return (
            <g key={tick}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#E5DFD3" strokeWidth="1" />
              <text
                x={padL - 8}
                y={y + 3}
                textAnchor="end"
                className="fill-muted text-[10px] font-mono"
              >
                {Math.round(tick * 100)}%
              </text>
            </g>
          )
        })}
        <path d={buildPath('train_acc')} fill="none" stroke="#55606B" strokeWidth="2" strokeDasharray="4 3" />
        <path d={buildPath('val_acc')} fill="none" stroke="#0B5D3B" strokeWidth="2.4" />
        <path d={buildPath('val_macro_f1')} fill="none" stroke="#9E2A2B" strokeWidth="1.8" />

        {epochs.map((d) => (
          <circle
            key={d.epoch}
            cx={xPos(d.epoch)}
            cy={yPos(d.val_acc)}
            r="2.6"
            fill="#0B5D3B"
          />
        ))}

        {[1, 6, 12, 18, maxEp]
          .filter((v, idx, arr) => v <= maxEp && arr.indexOf(v) === idx)
          .map((ep) => (
            <text
              key={ep}
              x={xPos(ep)}
              y={h - 10}
              textAnchor="middle"
              className="fill-muted text-[10px] font-mono"
            >
              Ep {ep}
            </text>
          ))}
      </svg>
      <div className="mt-2 flex flex-wrap items-center gap-5 text-xs text-muted">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-4 bg-cedar inline-block" /> Val Accuracy
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-4 bg-crimson inline-block" /> Val Macro-F1
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-4 border-t-2 border-dashed border-muted inline-block" /> Train Accuracy
        </span>
      </div>
    </div>
  )
}

export default function App() {
  const [activeTab, setActiveTab] = useState('recognize')
  const [health, setHealth] = useState(null)
  const [catalog, setCatalog] = useState([])
  const [testSamples, setTestSamples] = useState([])
  const [modelStats, setModelStats] = useState(null)
  const [statsError, setStatsError] = useState('')
  const [datasetPreview, setDatasetPreview] = useState(null)
  const [previewRowsLimit, setPreviewRowsLimit] = useState(10)
  const [selectedFigureIdx, setSelectedFigureIdx] = useState(0)
  const [catalogSearch, setCatalogSearch] = useState('')

  const [selectedFile, setSelectedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [selectedSourceLabel, setSelectedSourceLabel] = useState('')
  const [isDragging, setIsDragging] = useState(false)

  const [cameraOpen, setCameraOpen] = useState(false)
  const [cameraError, setCameraError] = useState('')
  const videoRef = useRef(null)
  const streamRef = useRef(null)
  const fileInputRef = useRef(null)

  const [analyzing, setAnalyzing] = useState(false)
  const [result, setResult] = useState(null)
  const [errorMsg, setErrorMsg] = useState('')

  useEffect(() => {
    fetch(`${API_BASE}/api/health`)
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => setHealth({ status: 'offline', model_loaded: false }))

    fetch(`${API_BASE}/api/classes`)
      .then((r) => r.json())
      .then((d) => setCatalog(d.classes || []))
      .catch(() => {})

    fetch(`${API_BASE}/api/test-samples?limit=8`)
      .then((r) => r.json())
      .then((d) => setTestSamples(d.samples || []))
      .catch(() => {})

    fetch(`${API_BASE}/api/model-stats`)
      .then(async (r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`)
        return r.json()
      })
      .then((d) => {
        setModelStats(d)
        setStatsError('')
      })
      .catch((err) => {
        setStatsError(
          `Impossible de charger /api/model-stats (${err.message}). Redémarrez le backend FastAPI (uvicorn backend.app:app --port 8000).`
        )
      })
  }, [])

  useEffect(() => {
    fetch(`${API_BASE}/api/dataset-preview?limit=${previewRowsLimit}`)
      .then(async (r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`)
        return r.json()
      })
      .then(setDatasetPreview)
      .catch(() => {})
  }, [previewRowsLimit])

  useEffect(() => {
    return () => {
      stopCamera()
      if (previewUrl && previewUrl.startsWith('blob:')) {
        URL.revokeObjectURL(previewUrl)
      }
    }
  }, [])

  const handleSelectFile = (file, sourceLabel = '') => {
    if (!file) return
    if (previewUrl && previewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(previewUrl)
    }
    setSelectedFile(file)
    setPreviewUrl(URL.createObjectURL(file))
    setSelectedSourceLabel(sourceLabel)
    setResult(null)
    setErrorMsg('')
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setIsDragging(false)
    const file = e.dataTransfer?.files?.[0]
    if (file && file.type.startsWith('image/')) {
      handleSelectFile(file)
    } else {
      setErrorMsg('Format non supporté. Veuillez déposer un fichier PNG, JPG ou WEBP.')
    }
  }

  const startCamera = async () => {
    setCameraError('')
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraError(
        "La capture caméra directe n'est pas prise en charge par ce navigateur."
      )
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
        audio: false,
      })
      streamRef.current = stream
      setCameraOpen(true)
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream
        }
      }, 50)
    } catch {
      setCameraError("Accès à la caméra refusé ou aucun périphérique vidéo disponible.")
    }
  }

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
    setCameraOpen(false)
  }

  const captureSnapshot = () => {
    if (!videoRef.current) return
    const video = videoRef.current
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth || 640
    canvas.height = video.videoHeight || 480
    const ctx = canvas.getContext('2d')
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    canvas.toBlob(
      (blob) => {
        if (blob) {
          const captured = new File([blob], 'camera-capture.png', { type: 'image/png' })
          handleSelectFile(captured, 'Capture caméra')
          stopCamera()
        }
      },
      'image/png',
      0.95
    )
  }

  const handleUseTestSample = async (sample) => {
    try {
      setErrorMsg('')
      const resp = await fetch(`${API_BASE}${sample.image_url}`)
      const blob = await resp.blob()
      const file = new File([blob], `${sample.crop_id}.png`, { type: 'image/png' })
      handleSelectFile(file, `Jeu de test · étiquette réelle : ${sample.true_class}`)
    } catch {
      setErrorMsg("Impossible de charger l'échantillon de test.")
    }
  }

  const handleAnalyze = async () => {
    if (!selectedFile) return
    setAnalyzing(true)
    setErrorMsg('')
    try {
      const formData = new FormData()
      formData.append('file', selectedFile)
      const resp = await fetch(`${API_BASE}/api/predict`, {
        method: 'POST',
        body: formData,
      })
      const data = await resp.json()
      if (!resp.ok) {
        throw new Error(data.detail || "Erreur lors de l'analyse.")
      }
      setResult(data)
    } catch (err) {
      setErrorMsg(err.message || 'Erreur de communication avec le backend FastAPI.')
    } finally {
      setAnalyzing(false)
    }
  }

  const handleReset = () => {
    if (previewUrl && previewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(previewUrl)
    }
    setSelectedFile(null)
    setPreviewUrl(null)
    setSelectedSourceLabel('')
    setResult(null)
    setErrorMsg('')
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  const filteredCatalog = catalog.filter((item) => {
    const q = catalogSearch.trim().toLowerCase()
    if (!q) return true
    return (
      item.class_key.toLowerCase().includes(q) ||
      item.name_fr.toLowerCase().includes(q) ||
      item.name_ar.includes(q) ||
      item.category_fr.toLowerCase().includes(q)
    )
  })

  const splits = modelStats?.dataset?.split_counts || { train: 0, val: 0, test: 0 }
  const totalSplit = Math.max((splits.train || 0) + (splits.val || 0) + (splits.test || 0), 1)
  const ev = modelStats?.evaluation || {}
  const tr = modelStats?.training || {}
  const comparison = modelStats?.comparison || null
  const comparisonModels = comparison?.models || []
  const activeComp =
    comparisonModels.find((m) => m.is_best) || comparisonModels[0] || null
  const activeFigure = modelStats?.figures?.[selectedFigureIdx]

  return (
    <div className="min-h-screen flex flex-col bg-paper text-ink">
      {/* Top 3px crimson/cedar structural rule */}
      <div className="h-[3px] w-full flex">
        <div className="w-1/2 bg-crimson" />
        <div className="w-1/2 bg-cedar" />
      </div>

      {/* Editorial Header & Menu */}
      <header className="bg-white border-b border-hairline sticky top-0 z-20">
        <div className="mx-auto max-w-6xl px-5">
          <div className="py-3.5 flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <BrandMark />
              <div>
                <div className="flex items-center gap-2">
                  <h1 className="text-lg font-bold tracking-tight text-ink">
                    MoroccoSign AI
                  </h1>
                  <span className="border border-hairline bg-paper px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-muted rounded-sm">
                    Code de la route · MA
                  </span>
                </div>
                <p className="text-xs text-muted">
                  Reconnaissance & Interprétation ·{' '}
                  <span className="font-arabic">علامات السير المغربية</span>
                </p>
              </div>
            </div>

            <div className="flex items-center gap-3 font-mono text-xs">
              <span
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 border rounded-sm ${
                  health?.model_loaded
                    ? 'border-cedar/30 bg-cedar/5 text-cedar'
                    : 'border-ochre/30 bg-ochre/5 text-ochre'
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    health?.model_loaded ? 'bg-cedar' : 'bg-ochre'
                  }`}
                />
                {health?.model_loaded
                  ? `${health.active_model_name || 'Modèle prêt'} · ${health.num_classes} classes (${health.device.toUpperCase()})`
                  : 'Modèle hors ligne'}
              </span>
            </div>
          </div>

          {/* Menu Bar */}
          <nav className="flex items-center gap-6 -mb-px overflow-x-auto text-sm">
            <button
              type="button"
              onClick={() => setActiveTab('recognize')}
              className={`py-2.5 border-b-2 font-medium whitespace-nowrap transition ${
                activeTab === 'recognize'
                  ? 'border-crimson text-ink'
                  : 'border-transparent text-muted hover:text-ink'
              }`}
            >
              Analyseur de panneau
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('stats')}
              className={`py-2.5 border-b-2 font-medium whitespace-nowrap inline-flex items-center gap-1.5 transition ${
                activeTab === 'stats'
                  ? 'border-crimson text-ink'
                  : 'border-transparent text-muted hover:text-ink'
              }`}
            >
              <BarChart3 className="h-4 w-4" />
              Statistiques &amp; Dataset
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('catalog')}
              className={`py-2.5 border-b-2 font-medium whitespace-nowrap inline-flex items-center gap-1.5 transition ${
                activeTab === 'catalog'
                  ? 'border-crimson text-ink'
                  : 'border-transparent text-muted hover:text-ink'
              }`}
            >
              <BookOpen className="h-4 w-4" />
              Catalogue ({catalog.length})
            </button>
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 mx-auto w-full max-w-6xl px-5 py-7">
        {activeTab === 'recognize' && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              {/* Left Column: Image Input */}
              <section className="lg:col-span-5 hairline-card overflow-hidden">
                <div className="px-5 py-3.5 bg-recessed/60 border-b border-hairline flex items-center justify-between">
                  <div>
                    <h2 className="text-sm font-semibold text-ink">1. Source de l&apos;image</h2>
                    <p className="text-xs text-muted font-arabic">إدخال صورة علامة المرور</p>
                  </div>
                  {previewUrl && (
                    <button
                      type="button"
                      onClick={handleReset}
                      className="text-xs text-muted hover:text-crimson inline-flex items-center gap-1 font-medium"
                    >
                      <RefreshCw className="h-3.5 w-3.5" /> Effacer
                    </button>
                  )}
                </div>

                <div className="p-5 space-y-4">
                  {cameraOpen ? (
                    <div className="space-y-3">
                      <div className="rounded border border-hairline overflow-hidden bg-black aspect-video">
                        <video ref={videoRef} autoPlay playsInline className="w-full h-full object-cover" />
                      </div>
                      <div className="flex gap-2">
                        <button
                          type="button"
                          onClick={captureSnapshot}
                          className="flex-1 inline-flex items-center justify-center gap-2 rounded bg-cedar px-4 py-2 text-sm font-medium text-white hover:bg-cedar/90 transition"
                        >
                          <Camera className="h-4 w-4" /> Prendre la photo
                        </button>
                        <button
                          type="button"
                          onClick={stopCamera}
                          className="inline-flex items-center justify-center rounded border border-hairline bg-white px-3 py-2 text-sm text-ink hover:bg-recessed"
                        >
                          <X className="h-4 w-4" />
                        </button>
                      </div>
                    </div>
                  ) : !previewUrl ? (
                    <div
                      onDragOver={(e) => {
                        e.preventDefault()
                        setIsDragging(true)
                      }}
                      onDragLeave={() => setIsDragging(false)}
                      onDrop={handleDrop}
                      className={`rounded border border-dashed p-7 text-center transition ${
                        isDragging
                          ? 'border-cedar bg-cedar/5'
                          : 'border-hairline bg-paper hover:border-muted'
                      }`}
                    >
                      <Upload className="h-6 w-6 mx-auto mb-2.5 text-muted" />
                      <p className="text-sm font-medium text-ink">
                        Déposez une image ou sélectionnez un fichier
                      </p>
                      <p className="text-xs text-muted mt-1 font-arabic">
                        اسحب الصورة هنا أو اخترها من جهازك
                      </p>
                      <div className="mt-4 flex flex-wrap justify-center gap-2">
                        <button
                          type="button"
                          onClick={() => fileInputRef.current?.click()}
                          className="inline-flex items-center gap-1.5 rounded bg-ink px-3.5 py-2 text-xs font-medium text-white hover:bg-ink/90 transition"
                        >
                          <ImageIcon className="h-3.5 w-3.5" /> Parcourir
                        </button>
                        <button
                          type="button"
                          onClick={startCamera}
                          className="inline-flex items-center gap-1.5 rounded border border-hairline bg-white px-3.5 py-2 text-xs font-medium text-ink hover:bg-recessed transition"
                        >
                          <Camera className="h-3.5 w-3.5" /> Caméra
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-2.5">
                      <div className="rounded border border-hairline bg-paper p-3 flex items-center justify-center min-h-[220px]">
                        <img
                          src={previewUrl}
                          alt="Aperçu du panneau"
                          className="max-h-60 object-contain"
                        />
                      </div>
                      {selectedSourceLabel && (
                        <p className="text-xs font-mono text-muted text-center">
                          {selectedSourceLabel}
                        </p>
                      )}
                    </div>
                  )}

                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={(e) => handleSelectFile(e.target.files?.[0])}
                  />

                  {cameraError && (
                    <div className="rounded border border-ochre/40 bg-ochre/5 p-3 text-xs text-ochre">
                      {cameraError}
                    </div>
                  )}

                  {errorMsg && (
                    <div className="rounded border border-crimson/40 bg-crimson/5 p-3 text-xs text-crimson">
                      {errorMsg}
                    </div>
                  )}

                  <button
                    type="button"
                    disabled={!selectedFile || analyzing}
                    onClick={handleAnalyze}
                    className="w-full inline-flex items-center justify-center gap-2 rounded bg-crimson px-4 py-2.5 text-sm font-medium text-white hover:bg-crimson/90 disabled:opacity-40 disabled:cursor-not-allowed transition"
                  >
                    {analyzing ? (
                      <>
                        <Loader2 className="h-4 w-4 animate-spin" /> Inférence IA en cours...
                      </>
                    ) : (
                      <>
                        Analyser le panneau · <span className="font-arabic">تحليل العلامة</span>
                      </>
                    )}
                  </button>
                </div>
              </section>

              {/* Right Column: Bilingual Output */}
              <section className="lg:col-span-7 hairline-card overflow-hidden min-h-[410px] flex flex-col">
                <div className="px-5 py-3.5 bg-recessed/60 border-b border-hairline flex items-center justify-between">
                  <div>
                    <h2 className="text-sm font-semibold text-ink">
                      2. Résultat &amp; Interprétation bilingue
                    </h2>
                    <p className="text-xs text-muted font-arabic">النتيجة والشرح باللغتين</p>
                  </div>
                  {result && (
                    <span
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium border rounded-sm ${
                        result.is_uncertain
                          ? 'border-ochre/40 bg-ochre/10 text-ochre'
                          : 'border-cedar/40 bg-cedar/10 text-cedar'
                      }`}
                    >
                      {result.is_uncertain ? (
                        <>
                          <AlertTriangle className="h-3.5 w-3.5" /> Incertain · غير مؤكد
                        </>
                      ) : (
                        <>
                          <CheckCircle2 className="h-3.5 w-3.5" /> Identifié · تم التعرف
                        </>
                      )}
                    </span>
                  )}
                </div>

                {!result ? (
                  <div className="flex-1 flex flex-col items-center justify-center p-10 text-center">
                    <p className="text-sm font-medium text-ink">
                      En attente d&apos;une image à analyser
                    </p>
                    <p className="text-xs text-muted mt-1 max-w-md">
                      Importez une photo de panneau routier ou choisissez un échantillon réel du jeu de test ci-dessous pour exécuter le modèle actif ({health?.active_model_name || 'MoroccoSign AI'}).
                    </p>
                    <p className="text-xs text-muted mt-2 font-arabic" dir="rtl">
                      أدخل صورة علامة مرور مغربية لعرض الاسم والفئة والشرح باللغتين العربية والفرنسية
                    </p>
                  </div>
                ) : (
                  <div className="p-5 space-y-5">
                    {result.is_uncertain && (
                      <div className="rounded border border-ochre/50 bg-ochre/5 p-3.5 flex items-start gap-3">
                        <AlertTriangle className="h-4 w-4 text-ochre shrink-0 mt-0.5" />
                        <div className="text-xs text-ink space-y-1">
                          <p className="font-semibold">
                            Seuil de sécurité activé : prédiction incertaine ou panneau inconnu
                          </p>
                          <p className="font-arabic text-muted" dir="rtl">
                            آلية الأمان: التوقع غير مؤكد أو العلامة غير مدرجة في قاعدة التدريب.
                          </p>
                        </div>
                      </div>
                    )}

                    {/* Bilingual Name & Category */}
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      <div className="rounded border border-hairline bg-paper p-4">
                        <div className="text-[11px] font-mono uppercase tracking-wider text-crimson">
                          {result.category_fr}
                        </div>
                        <h3 className="text-base font-bold text-ink mt-1">{result.name_fr}</h3>
                        <p className="text-xs font-mono text-muted mt-1.5">
                          class: {result.predicted_class}
                          {result.model_name ? ` · via ${result.model_name}` : ''}
                        </p>
                      </div>

                      <div className="rounded border border-hairline bg-paper p-4 text-right" dir="rtl">
                        <div className="text-[11px] font-semibold text-cedar font-arabic">
                          {result.category_ar}
                        </div>
                        <h3 className="text-base font-bold text-ink mt-1 font-arabic">
                          {result.name_ar}
                        </h3>
                        <p className="text-xs text-muted mt-1.5 font-arabic">
                          التصنيف وفق مدونة السير المغربية
                        </p>
                      </div>
                    </div>

                    {/* Confidence & Telemetry */}
                    <div className="rounded border border-hairline p-4 space-y-3">
                      <ConfidenceMeter value={result.confidence} isUncertain={result.is_uncertain} />
                      <div className="grid grid-cols-3 gap-3 pt-1 text-xs">
                        <div className="border-t border-hairline pt-2">
                          <div className="text-muted">Marge Top1-Top2</div>
                          <div className="font-mono font-semibold tabular-nums text-ink mt-0.5">
                            {(result.margin * 100).toFixed(1)}%
                          </div>
                        </div>
                        <div className="border-t border-hairline pt-2">
                          <div className="text-muted">Entropie normalisée</div>
                          <div className="font-mono font-semibold tabular-nums text-ink mt-0.5">
                            {result.norm_entropy.toFixed(3)}
                          </div>
                        </div>
                        <div className="border-t border-hairline pt-2">
                          <div className="text-muted">Seuil requis</div>
                          <div className="font-mono font-semibold tabular-nums text-ink mt-0.5">
                            {((result.thresholds?.confidence_threshold || 0.8) * 100).toFixed(0)}%
                          </div>
                        </div>
                      </div>
                    </div>

                    {/* Explanations */}
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      <div className="rounded border border-hairline p-4 space-y-1.5">
                        <div className="text-[11px] font-mono uppercase tracking-wider text-muted">
                          Explication (FR)
                        </div>
                        <p className="text-sm leading-relaxed text-ink">{result.explanation_fr}</p>
                      </div>
                      <div className="rounded border border-hairline p-4 space-y-1.5 text-right" dir="rtl">
                        <div className="text-[11px] font-semibold text-muted font-arabic">
                          الشرح (AR)
                        </div>
                        <p className="text-sm leading-relaxed text-ink font-arabic">
                          {result.explanation_ar}
                        </p>
                      </div>
                    </div>

                    {/* Top 3 */}
                    {result.top_predictions?.length > 0 && (
                      <div className="space-y-2">
                        <div className="text-[11px] font-mono uppercase tracking-wider text-muted">
                          Top-3 Softmax
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                          {result.top_predictions.map((cand, idx) => (
                            <div
                              key={cand.class_key}
                              className="rounded border border-hairline bg-paper px-3 py-2 text-xs"
                            >
                              <div className="flex items-center justify-between font-mono font-semibold text-ink">
                                <span>#{idx + 1}</span>
                                <span className="tabular-nums">{(cand.confidence * 100).toFixed(1)}%</span>
                              </div>
                              <div className="truncate text-ink mt-0.5 font-medium">{cand.name_fr}</div>
                              <div className="truncate text-muted font-arabic" dir="rtl">
                                {cand.name_ar}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </section>
            </div>

            {/* Real Test Samples Strip */}
            {testSamples.length > 0 && (
              <section className="hairline-card p-5 space-y-3">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h3 className="text-sm font-semibold text-ink">
                    Échantillons réels du jeu de test (non vus à l&apos;entraînement)
                  </h3>
                  <span className="text-xs font-mono text-muted">
                    Cliquer pour évaluer en direct via /api/predict
                  </span>
                </div>
                <div className="grid grid-cols-4 sm:grid-cols-8 gap-3">
                  {testSamples.map((s) => (
                    <button
                      key={s.crop_id}
                      type="button"
                      onClick={() => handleUseTestSample(s)}
                      className="group rounded border border-hairline bg-paper p-2 hover:border-cedar transition text-left"
                    >
                      <img
                        src={`${API_BASE}${s.image_url}`}
                        alt={s.true_class}
                        className="w-full aspect-square object-contain bg-white border border-hairline/60"
                      />
                      <div className="mt-1.5 text-[11px] font-mono text-ink truncate group-hover:text-cedar">
                        {s.true_class}
                      </div>
                    </button>
                  ))}
                </div>
              </section>
            )}
          </div>
        )}

        {activeTab === 'stats' && (
          <div className="space-y-6">
            {statsError && (
              <div className="rounded border border-crimson/40 bg-crimson/5 p-4 text-xs text-crimson">
                {statsError}
              </div>
            )}
            {/* Top Summary Metrics */}
            <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="hairline-card p-4">
                <div className="text-[11px] font-mono uppercase tracking-wider text-muted">
                  Précision Test (n={ev.test_samples || 0})
                </div>
                <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-cedar">
                  {(((activeComp?.test_accuracy ?? ev.test_accuracy) || 0) * 100).toFixed(2)}%
                </div>
                <div className="mt-1 text-xs text-muted font-mono">
                  Top-3: {(((activeComp?.test_top3_accuracy ?? ev.test_top3_accuracy) || 0) * 100).toFixed(2)}%
                </div>
              </div>

              <div className="hairline-card p-4">
                <div className="text-[11px] font-mono uppercase tracking-wider text-muted">
                  Macro-F1 / Sélective
                </div>
                <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-ink">
                  {(((activeComp?.test_macro_f1 ?? ev.test_macro_f1) || 0) * 100).toFixed(2)}%
                </div>
                <div className="mt-1 text-xs text-muted font-mono">
                  Sélective: {(((activeComp?.test_selective_accuracy ?? ev.test_selective_accuracy) || 0) * 100).toFixed(2)}%
                </div>
              </div>

              <div className="hairline-card p-4">
                <div className="text-[11px] font-mono uppercase tracking-wider text-muted">
                  Dashcam Maroc (MRSC-V)
                </div>
                <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-crimson">
                  {(((activeComp?.external_mrscv_dashcam?.dashcam_overall_acc ?? ev.external_mrscv_dashcam?.dashcam_overall_acc) || 0) * 100).toFixed(2)}%
                </div>
                <div className="mt-1 text-xs text-muted font-mono">
                  Zero-shot n={(activeComp?.external_mrscv_dashcam?.matched_known_crops ?? ev.external_mrscv_dashcam?.matched_known_crops) || 0}
                </div>
              </div>

              <div className="hairline-card p-4">
                <div className="text-[11px] font-mono uppercase tracking-wider text-muted">
                  Modèle Déployé (Actif)
                </div>
                <div className="mt-1 text-base font-bold text-ink truncate" title={activeComp?.display_name || tr.model_name}>
                  {activeComp?.display_name || tr.model_name || 'MoroccoSignCNN'}
                </div>
                <div className="mt-1 text-xs text-muted font-mono">
                  {activeComp?.param_count
                    ? `${(activeComp.param_count / 1000).toFixed(1)}k params · ${activeComp.cpu_latency_ms} ms`
                    : `${((tr.total_parameters || 0) / 1000).toFixed(1)}k params · Ep ${tr.best_epoch || '-'}`}
                </div>
              </div>
            </section>

            {/* 3-Model Comparison Table */}
            {comparisonModels.length > 0 && (
              <section className="hairline-card overflow-hidden">
                <div className="px-5 py-3.5 bg-recessed/60 border-b border-hairline flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-base font-bold text-ink">
                      Comparaison Multi-Modèles &amp; Sélection du Meilleur Modèle
                    </h2>
                    <p className="text-xs text-muted">
                      Évaluation équitable sur le même jeu de test (n={ev.test_samples || 902}) et dashcams marocaines (MRSC-V) ·{' '}
                      <span className="font-mono">0.45·Acc + 0.35·F1 + 0.20·MRSC-V</span>
                    </p>
                  </div>
                  {comparison?.best_model_name && (
                    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-mono border border-cedar/40 bg-cedar/10 text-cedar rounded-sm">
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      Actif : {comparison.best_model_name}
                    </span>
                  )}
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead>
                      <tr className="border-b border-hairline bg-paper font-mono text-[11px] uppercase text-muted">
                        <th className="py-2.5 px-3">Modèle</th>
                        <th className="py-2.5 px-3">Test Acc</th>
                        <th className="py-2.5 px-3">Top-3</th>
                        <th className="py-2.5 px-3">Macro-F1</th>
                        <th className="py-2.5 px-3">Sélective</th>
                        <th className="py-2.5 px-3">Dashcam MRSC-V</th>
                        <th className="py-2.5 px-3">Rejet OOD</th>
                        <th className="py-2.5 px-3">Latence CPU</th>
                        <th className="py-2.5 px-3">Score</th>
                        <th className="py-2.5 px-3">Statut</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-hairline font-mono tabular-nums">
                      {comparisonModels.map((m) => (
                        <tr
                          key={m.model_id}
                          className={m.is_best ? 'bg-cedar/5 font-medium' : 'hover:bg-paper/70'}
                        >
                          <td className="py-2.5 px-3 font-sans">
                            <div className="font-semibold text-ink">{m.display_name}</div>
                            <div className="text-[11px] text-muted">{m.family}</div>
                          </td>
                          <td className="py-2.5 px-3 text-ink">{(m.test_accuracy * 100).toFixed(2)}%</td>
                          <td className="py-2.5 px-3 text-muted">{(m.test_top3_accuracy * 100).toFixed(2)}%</td>
                          <td className="py-2.5 px-3 text-ink">{(m.test_macro_f1 * 100).toFixed(2)}%</td>
                          <td className="py-2.5 px-3 text-muted">{(m.test_selective_accuracy * 100).toFixed(2)}%</td>
                          <td className="py-2.5 px-3 text-ink">
                            {((m.external_mrscv_dashcam?.dashcam_overall_acc || 0) * 100).toFixed(2)}%
                          </td>
                          <td className="py-2.5 px-3 text-muted">
                            {((m.external_mrscv_dashcam?.ood_rejection_rate || 0) * 100).toFixed(1)}%
                          </td>
                          <td className="py-2.5 px-3 text-muted">{m.cpu_latency_ms.toFixed(1)} ms</td>
                          <td className="py-2.5 px-3 font-bold text-ink">{m.selection_score.toFixed(4)}</td>
                          <td className="py-2.5 px-3">
                            {m.is_best ? (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 text-[10px] uppercase border border-cedar/40 bg-cedar/10 text-cedar rounded-sm">
                                Déployé
                              </span>
                            ) : (
                              <span className="inline-flex items-center px-2 py-0.5 text-[10px] uppercase border border-hairline bg-paper text-muted rounded-sm">
                                Comparé
                              </span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}

            {/* Train / Validation / Test Split Breakdown */}
            <section className="hairline-card p-5 space-y-4">
              <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-hairline pb-3">
                <div>
                  <h2 className="text-base font-bold text-ink">
                    Répartition du Dataset : Entraînement, Validation &amp; Test
                  </h2>
                  <p className="text-xs text-muted">
                    {modelStats?.dataset?.final_clean_samples?.toLocaleString() || 0} images nettoyées retenues sur{' '}
                    {modelStats?.dataset?.total_raw_boxes?.toLocaleString() || 0} boîtes brutes ·{' '}
                    {modelStats?.dataset?.num_classes || 0} classes retenues ({modelStats?.dataset?.excluded_classes_count || 0} exclues) ·{' '}
                    {modelStats?.dataset?.unique_source_images?.toLocaleString() || 0} scènes uniques (0 fuite entre splits)
                  </p>
                </div>
                <span className="font-mono text-xs text-muted">
                  Floues retirées: {modelStats?.dataset?.blurry_removed || 0} · Doublons: {modelStats?.dataset?.duplicates_removed || 0}
                </span>
              </div>

              {/* Proportional Split Bar */}
              <div className="h-4 w-full flex rounded-sm overflow-hidden border border-hairline">
                <div
                  className="bg-cedar"
                  style={{ width: `${(splits.train / totalSplit) * 100}%` }}
                  title={`Train: ${splits.train}`}
                />
                <div
                  className="bg-ochre"
                  style={{ width: `${(splits.val / totalSplit) * 100}%` }}
                  title={`Validation: ${splits.val}`}
                />
                <div
                  className="bg-crimson"
                  style={{ width: `${(splits.test / totalSplit) * 100}%` }}
                  title={`Test: ${splits.test}`}
                />
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                <div className="rounded border border-hairline bg-paper p-3.5 flex items-center justify-between">
                  <div>
                    <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink">
                      <span className="h-2.5 w-2.5 bg-cedar inline-block" /> Train (Entraînement)
                    </div>
                    <div className="text-xs text-muted mt-0.5">
                      {((splits.train / totalSplit) * 100).toFixed(1)}% du dataset nettoyé
                    </div>
                  </div>
                  <div className="text-xl font-bold font-mono tabular-nums text-ink">
                    {(splits.train || 0).toLocaleString()}
                  </div>
                </div>

                <div className="rounded border border-hairline bg-paper p-3.5 flex items-center justify-between">
                  <div>
                    <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink">
                      <span className="h-2.5 w-2.5 bg-ochre inline-block" /> Validation
                    </div>
                    <div className="text-xs text-muted mt-0.5">
                      {((splits.val / totalSplit) * 100).toFixed(1)}% · sélection modèle &amp; seuils
                    </div>
                  </div>
                  <div className="text-xl font-bold font-mono tabular-nums text-ink">
                    {(splits.val || 0).toLocaleString()}
                  </div>
                </div>

                <div className="rounded border border-hairline bg-paper p-3.5 flex items-center justify-between">
                  <div>
                    <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink">
                      <span className="h-2.5 w-2.5 bg-crimson inline-block" /> Test (Évaluation finale)
                    </div>
                    <div className="text-xs text-muted mt-0.5">
                      {((splits.test / totalSplit) * 100).toFixed(1)}% · jamais vu à l&apos;entraînement
                    </div>
                  </div>
                  <div className="text-xl font-bold font-mono tabular-nums text-ink">
                    {(splits.test || 0).toLocaleString()}
                  </div>
                </div>
              </div>
            </section>

            {/* Convergence Chart + Report Diagrams */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              <section className="lg:col-span-5 hairline-card p-5 space-y-3">
                <div>
                  <h3 className="text-sm font-semibold text-ink">
                    Courbe d&apos;apprentissage par époque (données réelles)
                  </h3>
                  <p className="text-xs text-muted">
                    Meilleure validation à l&apos;époque {tr.best_epoch || '-'} :{' '}
                    <span className="font-mono font-semibold text-cedar">
                      {((tr.best_val_acc || 0) * 100).toFixed(2)}%
                    </span>
                  </p>
                </div>
                <EpochConvergenceChart epochs={tr.epochs} />
              </section>

              <section className="lg:col-span-7 hairline-card p-5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-ink">
                    Diagrammes d&apos;évaluation du modèle
                  </h3>
                  <div className="flex flex-wrap gap-1.5">
                    {(modelStats?.figures || []).map((fig, idx) => (
                      <button
                        key={fig.filename}
                        type="button"
                        onClick={() => setSelectedFigureIdx(idx)}
                        className={`px-2 py-1 text-[11px] font-mono rounded-sm border transition ${
                          selectedFigureIdx === idx
                            ? 'border-ink bg-ink text-white'
                            : 'border-hairline bg-paper text-muted hover:text-ink'
                        }`}
                      >
                        {idx + 1}. {fig.filename.replace(/^\d+_/, '').replace('.png', '').replace(/_/g, ' ')}
                      </button>
                    ))}
                  </div>
                </div>

                {activeFigure && (
                  <div className="space-y-2">
                    <div className="text-xs font-medium text-muted">{activeFigure.title}</div>
                    <div className="rounded border border-hairline bg-paper p-2 flex justify-center">
                      <img
                        src={`${API_BASE}${activeFigure.url}`}
                        alt={activeFigure.title}
                        className="max-h-[380px] w-auto object-contain"
                      />
                    </div>
                  </div>
                )}
              </section>
            </div>

            {/* Dataset Preview Table (First 5 or 10 lines) */}
            <section className="hairline-card overflow-hidden">
              <div className="px-5 py-3.5 bg-recessed/60 border-b border-hairline flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <Database className="h-4 w-4 text-cedar" />
                  <div>
                    <h3 className="text-sm font-semibold text-ink">
                      Aperçu tabulaire du dataset nettoyé (`data/processed/metadata.csv`)
                    </h3>
                    <p className="text-xs text-muted">
                      Affichage des {previewRowsLimit} premières lignes sur{' '}
                      {(datasetPreview?.total_rows || 0).toLocaleString()} échantillons
                    </p>
                  </div>
                </div>
                <div className="inline-flex border border-hairline rounded-sm overflow-hidden font-mono text-xs">
                  {[5, 10].map((n) => (
                    <button
                      key={n}
                      type="button"
                      onClick={() => setPreviewRowsLimit(n)}
                      className={`px-3 py-1 transition ${
                        previewRowsLimit === n
                          ? 'bg-ink text-white'
                          : 'bg-white text-muted hover:text-ink'
                      }`}
                    >
                      {n} lignes
                    </button>
                  ))}
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-hairline bg-paper font-mono text-[11px] uppercase text-muted">
                      <th className="py-2.5 px-3">#</th>
                      <th className="py-2.5 px-3">Image</th>
                      <th className="py-2.5 px-3">Split</th>
                      <th className="py-2.5 px-3">Classe</th>
                      <th className="py-2.5 px-3">ID</th>
                      <th className="py-2.5 px-3">BBox (px)</th>
                      <th className="py-2.5 px-3">Netteté (LapVar)</th>
                      <th className="py-2.5 px-3">image_id</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline font-mono">
                    {(datasetPreview?.rows || []).map((r) => (
                      <tr key={r.crop_id} className="hover:bg-paper/70">
                        <td className="py-2 px-3 text-muted tabular-nums">{r.row_index}</td>
                        <td className="py-2 px-3">
                          <img
                            src={`${API_BASE}${r.image_url}`}
                            alt={r.category_name}
                            className="h-9 w-9 object-contain bg-white border border-hairline"
                          />
                        </td>
                        <td className="py-2 px-3">
                          <span
                            className={`px-1.5 py-0.5 text-[10px] uppercase border rounded-sm ${
                              r.split === 'train'
                                ? 'border-cedar/40 text-cedar bg-cedar/5'
                                : r.split === 'val'
                                  ? 'border-ochre/40 text-ochre bg-ochre/5'
                                  : 'border-crimson/40 text-crimson bg-crimson/5'
                            }`}
                          >
                            {r.split}
                          </span>
                        </td>
                        <td className="py-2 px-3 font-sans font-medium text-ink">{r.category_name}</td>
                        <td className="py-2 px-3 tabular-nums text-muted">{r.label_id}</td>
                        <td className="py-2 px-3 tabular-nums text-muted">
                          {r.bbox_w} × {r.bbox_h}
                        </td>
                        <td className="py-2 px-3 tabular-nums text-muted">
                          {r.laplacian_var ?? '-'}
                        </td>
                        <td className="py-2 px-3 text-muted max-w-[160px] truncate">{r.image_id}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        )}

        {activeTab === 'catalog' && (
          <section className="hairline-card p-5 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-hairline pb-4">
              <div>
                <h2 className="text-base font-bold text-ink">
                  Référentiel des {catalog.length} panneaux marocains reconnus
                </h2>
                <p className="text-xs text-muted font-arabic">
                  قائمة علامات المرور المغربية المدعومة باللغتين العربية والفرنسية
                </p>
              </div>
              <div className="relative w-full sm:w-72">
                <Search className="h-4 w-4 text-muted absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={catalogSearch}
                  onChange={(e) => setCatalogSearch(e.target.value)}
                  placeholder="Rechercher (stop, vitesse, قف)..."
                  className="w-full rounded border border-hairline bg-paper pl-9 pr-3 py-1.5 text-sm focus:outline-none focus:border-ink"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {filteredCatalog.map((item) => (
                <div
                  key={item.class_key}
                  className="rounded border border-hairline bg-paper/40 p-4 space-y-2"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <span className="text-[10px] font-mono uppercase tracking-wider text-crimson">
                        {item.category_fr}
                      </span>
                      <h3 className="text-sm font-semibold text-ink">{item.name_fr}</h3>
                    </div>
                    <div className="text-right" dir="rtl">
                      <span className="text-[10px] font-semibold text-cedar font-arabic">
                        {item.category_ar}
                      </span>
                      <h3 className="text-sm font-semibold text-ink font-arabic">{item.name_ar}</h3>
                    </div>
                  </div>
                  <p className="text-xs text-muted leading-relaxed">{item.explanation_fr}</p>
                  <p className="text-xs text-muted leading-relaxed font-arabic text-right" dir="rtl">
                    {item.explanation_ar}
                  </p>
                </div>
              ))}
            </div>
          </section>
        )}
      </main>

      <footer className="border-t border-hairline bg-white py-3.5 text-center text-xs text-muted">
        MoroccoSign AI · CNN PyTorch entraîné from scratch · Code de la route marocain
      </footer>
    </div>
  )
}
