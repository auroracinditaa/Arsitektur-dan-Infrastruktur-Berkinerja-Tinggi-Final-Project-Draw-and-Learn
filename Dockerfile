# The Draw & Learn game server as a container, for public hosting (Render, see render.yaml).
#   docker build -t draw-and-learn . && docker run -p 10000:10000 draw-and-learn
FROM python:3.12-slim

RUN useradd -m -u 1000 app
USER app
ENV HOME=/home/app PATH=/home/app/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/app/draw-and-learn

# CPU-only PyTorch: the default build bundles ~2 GB of CUDA libraries the server never uses.
RUN pip install --no-cache-dir --user torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user numpy==2.1.3 opencv-python-headless==4.10.0.84

# The upstream CNN definition, unchanged (uvipen/QuickDraw, MIT licence), at the commit we used.
RUN mkdir -p third_party/QuickDraw/src && python -c "import urllib.request; urllib.request.urlretrieve('https://raw.githubusercontent.com/uvipen/QuickDraw/cb5173da56885c722e92156ca4d965ae83be7936/src/model.py', 'third_party/QuickDraw/src/model.py')"

# Only what the game needs: no dataset, benchmark or training code.
COPY --chown=app dal_common.py game_server.py ./
COPY --chown=app game/index.html game/stats.html game/word_list.json game/
COPY --chown=app models/quickdraw_345_final.pt models/

# Render tells the app which port to use in $PORT. --log '': no per-guess CSV on a public server
# (the live panel at /stats keeps its numbers in memory).
EXPOSE 10000
CMD ["sh", "-c", "exec python game_server.py --host 0.0.0.0 --port ${PORT:-10000} --log ''"]
