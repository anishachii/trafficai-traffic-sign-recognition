
import { useRef, useState } from "react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);

  const fileInputRef = useRef(null);

  const selectFile = (selectedFile) => {
    if (!selectedFile) return;

    const allowedTypes = [
      "image/png",
      "image/jpeg",
      "image/x-portable-pixmap",
      "image/x-portable-graymap",
      "image/x-portable-bitmap"
    ];

    const extensionAllowed = /\.(png|jpg|jpeg|ppm)$/i.test(
      selectedFile.name
    );

    if (!allowedTypes.includes(selectedFile.type) && !extensionAllowed) {
      setError("Please select a PNG, JPG, JPEG or PPM image.");
      return;
    }

    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setResult(null);
    setError("");
  };

  const handleFileChange = (event) => {
    selectFile(event.target.files[0]);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setDragging(false);
    selectFile(event.dataTransfer.files[0]);
  };

  const handlePrediction = async () => {
    if (!file) {
      setError("Please upload a traffic sign image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(
        `${API_URL}/predict/visualize`,
        {
          method: "POST",
          body: formData
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }

      setResult(data);

    } catch (err) {
      setError(
        err.message || "Cannot connect to TrafficAI backend."
      );
    } finally {
      setLoading(false);
    }
  };

  const resetApplication = () => {
    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setFile(null);
    setPreview(null);
    setResult(null);
    setError("");

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  return (
    <div className="app">

      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">T</div>

          <div>
            <h1>TrafficAI</h1>
            <span>Intelligent Vision System</span>
          </div>
        </div>

        <div className="system-status">
          <span className="status-dot"></span>
          AI SYSTEM
          <span className="status-label">ONLINE</span>
        </div>
      </header>

      <main className="dashboard">

        <section className="hero">
          <div className="hero-content">
            <span className="eyebrow">
              COMPUTER VISION · DEEP LEARNING
            </span>

            <h2>
              Understand the road.
              <span> Instantly.</span>
            </h2>

            <p>
              Upload a traffic sign image and let our CNN model
              identify it, estimate its confidence and visualize
              the regions influencing its prediction.
            </p>

            <div className="hero-tags">
              <span>PyTorch</span>
              <span>GTSRB Dataset</span>
              <span>43 Classes</span>
              <span>Grad-CAM</span>
            </div>
          </div>

          <div className="hero-graphic">
            <div className="graphic-circle">
              <div className="graphic-inner">AI</div>
              <span className="orbit orbit-one"></span>
              <span className="orbit orbit-two"></span>
            </div>
            <div className="graphic-caption">
              NEURAL NETWORK
            </div>
          </div>
        </section>

        <section className="workspace">

          <div className="section-heading">
            <div>
              <span className="section-number">01 / ANALYSIS</span>
              <h2>Image Recognition</h2>
            </div>

            {file && (
              <button
                className="reset-button"
                onClick={resetApplication}
              >
                Reset analysis
              </button>
            )}
          </div>

          <div className="upload-panel">

            <div
              className={`dropzone ${dragging ? "dragging" : ""}`}
              onDragOver={(event) => {
                event.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".png,.jpg,.jpeg,.ppm"
                onChange={handleFileChange}
                hidden
              />

              {preview ? (
                <>
                  <img
                    className="upload-preview"
                    src={preview}
                    alt="Selected traffic sign"
                  />

                  <h3>{file.name}</h3>
                  <p>Image ready for analysis</p>
                </>
              ) : (
                <>
                  <div className="upload-icon">↑</div>
                  <h3>Drop your image here</h3>
                  <p>or click to browse your files</p>
                  <span className="file-types">
                    PNG · JPG · JPEG · PPM
                  </span>
                </>
              )}
            </div>

            <button
              className="analyze-button"
              onClick={handlePrediction}
              disabled={!file || loading}
            >
              {loading ? (
                <>
                  <span className="spinner"></span>
                  Analyzing image...
                </>
              ) : (
                <>
                  Analyze Traffic Sign
                  <span>→</span>
                </>
              )}
            </button>

            {error && (
              <div className="error-message">
                {error}
              </div>
            )}

          </div>

          {result && (
            <div className="results-area">

              <div className="section-heading results-heading">
                <div>
                  <span className="section-number">02 / RESULTS</span>
                  <h2>Analysis Report</h2>
                </div>

                <span className="completed-label">
                  ANALYSIS COMPLETE
                </span>
              </div>

              <div className="metrics-grid">

                <div className="metric-card primary-metric">
                  <span className="metric-label">
                    DETECTED TRAFFIC SIGN
                  </span>

                  <h3>{result.class_name}</h3>

                  <span className="metric-subtitle">
                    Class ID: {result.predicted_class}
                  </span>
                </div>

                <div className="metric-card">
                  <span className="metric-label">
                    MODEL CONFIDENCE
                  </span>

                  <div className="metric-value">
                    {(result.confidence * 100).toFixed(2)}%
                  </div>

                  <span className="metric-subtitle">
                    Top prediction probability
                  </span>
                </div>

                <div className="metric-card">
                  <span className="metric-label">
                    INFERENCE LATENCY
                  </span>

                  <div className="metric-value">
                    {result.latency_ms}
                    <small> ms</small>
                  </div>

                  <span className="metric-subtitle">
                    Prediction and Grad-CAM
                  </span>
                </div>

              </div>

              <div className="result-grid">

                <div className="panel top-five-panel">
                  <div className="panel-heading">
                    <div>
                      <span className="panel-kicker">
                        CLASSIFICATION
                      </span>
                      <h3>Top 5 Predictions</h3>
                    </div>

                    <span className="panel-badge">
                      RANKING
                    </span>
                  </div>

                  <div className="predictions-list">

                    {result.top_predictions.map(
                      (prediction, index) => (
                        <div
                          className={`prediction-row ${
                            index === 0 ? "best-prediction" : ""
                          }`}
                          key={prediction.class_id}
                        >
                          <div className="prediction-topline">
                            <div className="prediction-name">
                              <span className="rank">
                                {String(index + 1).padStart(2, "0")}
                              </span>

                              <span>
                                {prediction.class_name}
                              </span>
                            </div>

                            <strong>
                              {(prediction.confidence * 100).toFixed(2)}%
                            </strong>
                          </div>

                          <div className="prediction-track">
                            <div
                              className="prediction-bar"
                              style={{
                                width: `${prediction.confidence * 100}%`
                              }}
                            ></div>
                          </div>
                        </div>
                      )
                    )}

                  </div>
                </div>

                <div className="panel explanation-panel">
                  <div className="panel-heading">
                    <div>
                      <span className="panel-kicker">
                        MODEL INTERPRETABILITY
                      </span>
                      <h3>Visual Explanation</h3>
                    </div>

                    <span className="panel-badge">
                      GRAD-CAM
                    </span>
                  </div>

                  <p className="explanation-text">
                    Compare the original image with the heatmap
                    generated from the model's gradients.
                  </p>

                  <div className="image-comparison">

                    <div className="comparison-item">
                      <img
                        src={preview}
                        alt="Original traffic sign"
                      />
                      <span>ORIGINAL IMAGE</span>
                    </div>

                    <div className="comparison-item">
                      <img
                        src={`data:image/png;base64,${result.visualization}`}
                        alt="Grad-CAM heatmap"
                      />
                      <span>GRAD-CAM HEATMAP</span>
                    </div>

                  </div>

                  <div className="heatmap-legend">
                    <span className="legend-dot"></span>
                    Red areas indicate stronger Grad-CAM activation.
                  </div>

                </div>

              </div>

              <div className="report-footer">
                <span>MODEL: TrafficSignCNN</span>
                <span>FRAMEWORK: PyTorch</span>
                <span>DATASET: GTSRB</span>
                <span>DEVICE: CPU / GPU</span>
              </div>

            </div>
          )}

        </section>

      </main>

      <footer className="footer">
        <div>
          <strong>TrafficAI</strong>
          <span>Traffic Sign Recognition System</span>
        </div>

        <p>
          Deep Learning & MLOps Project · 2026–2027
        </p>
      </footer>

    </div>
  );
}

export default App;
