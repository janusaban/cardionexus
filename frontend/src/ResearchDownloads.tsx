import { useEffect, useState } from "react";

import {
  Download,
  FileText,
  Search,
} from "lucide-react";

import "./App.css";


const API =
  import.meta.env.VITE_API_URL ||
  "http://127.0.0.1:8000";


interface ResearchArtifact {

  id: string;
  label: string;
  category: string;
  format: string;
  filename: string;
  available: boolean;
  size_bytes: number | null;
  download_url: string;

}


const CATEGORIES = [
  { id: "all", label: "All files" },
  { id: "statistics", label: "Statistics" },
  { id: "figures", label: "Figures" },
  { id: "predictions", label: "Predictions" },
  { id: "metrics", label: "Metrics" },
];


function formatBytes(bytes: number | null) {

  if (bytes == null) return "-";

  if (bytes >= 1024 * 1024) {

    return (
      bytes / (1024 * 1024)
    ).toFixed(2) + " MB";

  }

  if (bytes >= 1024) {

    return (
      bytes / 1024
    ).toFixed(1) + " KB";

  }

  return `${bytes} B`;

}


export default function ResearchDownloads() {

  const [artifacts, setArtifacts] =
    useState<ResearchArtifact[]>([]);

  const [category, setCategory] =
    useState("all");

  const [search, setSearch] =
    useState("");

  const [loading, setLoading] =
    useState(true);

  const [error, setError] =
    useState<string | null>(null);


  useEffect(() => {

    const controller = new AbortController();

    fetch(`${API}/api/exports`, {
      signal: controller.signal,
    })

      .then(async (response) => {

        if (!response.ok) {

          throw new Error(
            `Request failed: ${response.status}`
          );

        }

        return response.json() as Promise<
          ResearchArtifact[]
        >;

      })

      .then((data) => {

        setArtifacts(data);
        setLoading(false);

      })

      .catch((error: unknown) => {

        if (controller.signal.aborted) return;

        setError(
          error instanceof Error
            ? error.message
            : "Unable to load research files."
        );

        setLoading(false);

      });

    return () => controller.abort();

  }, []);


  const available = artifacts.filter(
    (artifact) => artifact.available
  );


  const filtered = artifacts.filter(
    (artifact) => {

      const matchesCategory = (
        category === "all" ||
        artifact.category === category
      );

      const query = search.toLowerCase();

      const matchesSearch = (
        artifact.label.toLowerCase().includes(query) ||
        artifact.filename.toLowerCase().includes(query)
      );

      return matchesCategory && matchesSearch;

    }
  );


  return (

    <section className="panel downloads-panel">

      <div className="panel-header">

        <div>

          <h2>Research artifacts</h2>

          <p>
            Download benchmark results and research figures
          </p>

        </div>

        <span className="class-pill">

          {available.length} files available

        </span>

      </div>


      <div className="downloads-categories">

        {CATEGORIES.map((item) => (

          <button

            key={item.id}

            className={
              category === item.id
                ? "download-tab active"
                : "download-tab"
            }

            onClick={() => setCategory(item.id)}

          >

            {item.label}

            <span>

              {item.id === "all"
                ? artifacts.length
                : artifacts.filter(
                    (artifact) =>
                      artifact.category === item.id
                  ).length}

            </span>

          </button>

        ))}

      </div>


      <div className="downloads-search">

        <Search size={17} />

        <input

          type="search"

          placeholder="Search research files..."

          aria-label="Search research files"

          value={search}

          onChange={(event) =>
            setSearch(event.target.value)
          }

        />

      </div>


      {loading && (

        <div className="empty-state">
          Loading research artifacts...
        </div>

      )}


      {error && (

        <p className="error-text">
          {error}
        </p>

      )}


      {!loading && !error && (

        <>

          <p className="muted">

            Showing {filtered.length} of{" "}
            {artifacts.length} files

          </p>


          <div className="download-list">

            {filtered.map((artifact) => (

              <div
                className="download-item"
                key={artifact.id}
              >

                <div className="download-file-icon">

                  <FileText size={21} />

                </div>


                <div className="download-file-info">

                  <strong>
                    {artifact.label}
                  </strong>

                  <small>
                    {artifact.filename}
                  </small>

                </div>


                <span className="download-format">

                  {artifact.format.toUpperCase()}

                </span>


                <span className="download-size">

                  {formatBytes(artifact.size_bytes)}

                </span>


                {artifact.available ? (

                  <a

                    className="download-action"

                    href={`${API}${artifact.download_url}`}

                    aria-label={`Download ${artifact.filename}`}

                  >

                    <Download size={16} />

                    Download

                  </a>

                ) : (

                  <span className="neutral-pill">
                    Unavailable
                  </span>

                )}

              </div>

            ))}

          </div>


          {filtered.length === 0 && (

            <div className="empty-state">

              No files match your search.

            </div>

          )}

        </>

      )}

    </section>

  );

}