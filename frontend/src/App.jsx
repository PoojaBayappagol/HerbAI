import { useState } from "react";
import axios from "axios";
import {
  Leaf,
  Upload,
  Image,
  Loader2,
  ScanSearch
} from "lucide-react";
import "./App.css";

function App() {
  const [selectedImage, setSelectedImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Select leaf image
  const handleImageChange = (event) => {
    const file = event.target.files[0];

    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setError("Please select a valid image.");
      return;
    }

    setSelectedImage(file);
    setPreview(URL.createObjectURL(file));
    setPrediction(null);
    setError("");
  };

  // Identify plant
  const identifyPlant = async () => {
    if (!selectedImage) {
      setError("Please select a leaf image.");
      return;
    }

    const formData = new FormData();
    formData.append("image", selectedImage);

    try {
      setLoading(true);
      setError("");
      setPrediction(null);

      const response = await axios.post(
        "http://127.0.0.1:5001/api/predict",
        formData
      );

      setPrediction(response.data.prediction);

    } catch (err) {
      setError(
        err.response?.data?.error ||
        "Prediction failed. Please check the backend."
      );
    } finally {
      setLoading(false);
    }
  };

  // Identify another leaf
  const resetIdentification = () => {
    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setSelectedImage(null);
    setPreview(null);
    setPrediction(null);
    setError("");

    // Reset file input
    document.getElementById("leaf-input").value = "";
  };

  return (
    <div className="app">

      {/* Navbar */}
      <header className="navbar">
        <div className="logo">
          <Leaf size={27} />
          <span>HerbAI</span>
        </div>

        <span className="nav-subtitle">
          Medicinal Plant Recognition
        </span>
      </header>

      <main className="main-content">

        {/* Heading */}
        <section className="heading">
          <span className="section-tag">
            DEEP LEARNING BASED IDENTIFICATION
          </span>

          <h1>Medicinal Plant Identification</h1>

          <p>
            Upload a leaf image to identify its medicinal plant.
          </p>
        </section>

        {/* Main Workspace */}
        <section className="workspace">

          {/* Upload Section */}
          <div className="upload-panel">

            <div className="panel-heading">
              <h2>Upload Image</h2>
              <span>01</span>
            </div>

            <label className="upload-area">

              {preview ? (
                <img
                  src={preview}
                  alt="Selected medicinal leaf"
                />
              ) : (
                <div className="upload-placeholder">

                  <div className="upload-icon">
                    <Upload size={28} />
                  </div>

                  <h3>Select leaf image</h3>

                  <p>Click to browse your device</p>

                  <span>JPG · JPEG · PNG · WEBP</span>

                </div>
              )}

              <input
                id="leaf-input"
                type="file"
                accept="image/png,image/jpeg,image/webp"
                onChange={handleImageChange}
                hidden
              />

            </label>

            {selectedImage && (
              <div className="file-info">
                <Image size={16} />
                <span>{selectedImage.name}</span>
              </div>
            )}

            <button
              className="identify-button"
              onClick={identifyPlant}
              disabled={!selectedImage || loading}
            >
              {loading ? (
                <>
                  <Loader2 className="spin" size={19} />
                  Processing...
                </>
              ) : (
                <>
                  <ScanSearch size={19} />
                  Identify Plant
                </>
              )}
            </button>

            {error && (
              <p className="error-message">{error}</p>
            )}

          </div>

          {/* Result Section */}
          <div className="result-panel">

            <div className="panel-heading">
              <h2>Identification Result</h2>
              <span>02</span>
            </div>

            {prediction ? (

              <div className="result-content">

                <div className="success-icon">
                  <Leaf size={30} />
                </div>

                <span className="result-status">
                  PREDICTION COMPLETE
                </span>

                <h2>
                  {prediction.plant_name.replaceAll("_", " ")}
                </h2>

                <div className="confidence-section">

                  <div className="confidence-heading">
                    <span>Model confidence</span>
                    <strong>
                      {prediction.confidence}%
                    </strong>
                  </div>

                  <div className="confidence-track">
                    <div
                      className="confidence-fill"
                      style={{
                        width: `${prediction.confidence}%`
                      }}
                    />
                  </div>

                </div>

                {/* Identify Another Leaf Button */}
                <button
                  className="identify-button another-button"
                  onClick={resetIdentification}
                >
                  <Upload size={18} />
                  Identify Another Leaf
                </button>

              </div>

            ) : (

              <div className="empty-result">

                <div className="empty-icon">
                  <ScanSearch size={38} />
                </div>

                <h3>Awaiting Image</h3>

                <p>
                  Your identification result will appear here.
                </p>

              </div>

            )}

          </div>

        </section>

      </main>

    </div>
  );
}

export default App;
