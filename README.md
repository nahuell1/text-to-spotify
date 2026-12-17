# Text to Spotify Playlist Generator

![Python](https://img.shields.io/badge/python-3.14-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168.1-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

An interactive web application that converts text into a Spotify playlist by finding songs whose titles match words and phrases from your input text.

> Demo (without AI paraphrasing) https://text-to-spotify.onrender.com/

## 🎵 Features

- **Text Conversion**: Turn a short message into a Spotify playlist
- **Smart Matching**: Uses advanced algorithms to find song matches for phrases, not just individual words
- **Paraphrasing**: Generates alternative versions of your text to improve song matching
- **Interactive UI**: Color-coded visualization shows which parts of your text are covered
- **Multiple Match Options**: Provides multiple song options for each part of your text
- **Selective Playlist Creation**: Choose which songs to include in your final playlist
- **API Integration**: Seamless Spotify authentication and playlist creation


## 💻 Installation

### Prerequisites

- Python 3.14
- Optional: Ollama or an OpenAI API key and for paraphrasing

### Option 1: Local Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/nahuell1/text-to-spotify.git
   cd text-to-spotify
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install --require-hashes -r requirements.txt
   ```

4. Create a Spotify Developer application:
   - Go to [Spotify Developer Dashboard](https://developer.spotify.com/dashboard)
   - Create a new application
   - Set the redirect URI to `http://127.0.0.1:8000/callback`
   - Note your Client ID and Client Secret

5. Create a `.env` file:
   ```
   # Spotify API credentials (required)
   SPOTIPY_CLIENT_ID=your_spotify_client_id
   SPOTIPY_CLIENT_SECRET=your_spotify_client_secret
   SPOTIPY_REDIRECT_URI=http://127.0.0.1:8000/callback

   # Paraphrasing options (optional)
   # Options: "none", "ollama", "openai"
   PARAPHRASE_PROVIDER=none

   # Ollama configuration (required if PARAPHRASE_PROVIDER=ollama)
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL=llama3

   # OpenAI configuration (required if PARAPHRASE_PROVIDER=openai)
   OPENAI_API_KEY=your_openai_api_key
   OPENAI_MODEL=gpt-3.5-turbo

   ```

6. Run the application:
   ```bash
   uvicorn app.main:app --reload --no-access-log
   ```

7. Open your browser and go to `http://127.0.0.1:8000`

### Option 2: Docker Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/nahuell1/text-to-spotify.git
   cd text-to-spotify
   ```

2. Create a `.env` file as described above

3. Build and run with Docker Compose:
   ```bash
   docker-compose up --build
   ```

4. Open your browser and go to `http://127.0.0.1:8000`

## 🎮 Usage

1. Type a short message (1–24 words, 180 characters max) and connect to Spotify.
2. Choose **Find songs**. Only opt in to sending your text to the configured paraphrase provider if desired.
3. Review titles in order. Green highlights show covered words; dotted words are gaps. Try another version if available, choose a different artist, or skip any phrase. A longer title may contain extra words; repeats are labeled.
4. Edit the playlist name. **Create private playlist** writes the selected tracks to your own library in order. If Spotify requests a delay after creating the playlist, you can add tracks to that same playlist from the preview. If the outcome is unknown, check your library before starting again.

### Hosting and API notes

- Single worker/instance only. Sessions, OAuth state, the latest preview and its submission receipt live in memory. Restarting signs users out. Use shared storage with atomic claims before scaling. Disconnect clears this app session, not Spotify account permissions.
- Register the exact callback and open the app on that same host (127.0.0.1 locally, HTTPS in production). Suppress query strings in proxy/access logs, especially for the callback. Configure ingress request and login limits before public use. Existing users must reconnect.
- Requests use Spotify’s [updated playlist endpoints](https://developer.spotify.com/documentation/web-api/tutorials/february-2026-migration-guide) and [search limit](https://developer.spotify.com/documentation/web-api/reference/search). App access and Spotify account eligibility still apply.
- Each search has a 40-query budget and stops starting new queries after 22 seconds. Matching is greedy, up to four words, not guaranteed to find optimal coverage. A partial search is labeled.
- API change: use the returned preview token, zero-based candidate index, playlist title and one track ID or null per phrase for POST /create-playlist. Old clients posting arbitrary song objects must update. See /api/docs.
- The bundled OpenAI client is only used when the hosting operator configures OpenAI and the user opts in for that search.

### Offline integration tests (after installing dependencies)

```bash
pip install --require-hashes -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m playwright install chromium
PYTHONPATH=. python tests/browser_smoke.py   # or set CHROMIUM to a browser executable
```

The hash-locked requirements are resolved for Python 3.14. Regenerate with `uv pip compile --upgrade --generate-hashes --python-version 3.14 requirements.in -o requirements.txt` and repeat for `requirements-dev.in`. Both suites mock Spotify. No account or real playlist is used.

## 🔄 Advanced Features

### Paraphrasing Providers

The application can use different providers to generate paraphrases of your text to improve song matching:

- **None**: Uses only the original text
- **Ollama**: Uses a local Ollama instance with models like llama3
- **OpenAI**: Uses OpenAI's API for high-quality paraphrases (requires API key)

## 🏗️ Project Structure

```
text-to-spotify/
├── app/
│   ├── main.py             # Main application logic
│   ├── spotify_client.py   # Spotify API integration
│   ├── text_processor.py   # Text processing utilities
│   ├── utils.py            # Utility functions and helpers
│   └── templates/
│       └── index.html      # Web interface
├── logs/                   # Log files directory
├── requirements.txt        # Python dependencies
├── Dockerfile              # Docker configuration
├── docker-compose.yml      # Docker Compose configuration
├── .dockerignore           # Docker ignore file
├── .env                    # Environment variables (create from .env.example)
└── README.md               # This file
```

## 🛣️ Roadmap

- [ ] Add user accounts for saving favorite playlists
- [ ] Improve matching algorithm with machine learning
- [ ] Support for multiple languages
- [ ] Mobile application

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Spotify Web API](https://developer.spotify.com/documentation/web-api/) for providing the API
- [FastAPI](https://fastapi.tiangolo.com/) for the web framework
