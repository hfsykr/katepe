import os
import struct
import sqlite3
import sqlite_vec
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from pathlib import Path

from ktp import process_ktp, get_face_embedding

app = Flask(__name__)
app.secret_key = "super_secret_key"
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

EMBEDDING_DIM = 512

def serialize_f32(vector: list[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *vector)

def get_db():
    conn = sqlite3.connect("ktp_database.db")
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS ktp_users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nik TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL
        )
    """)

    conn.execute(f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS ktp_embeddings USING vec0(
            embedding float[{EMBEDDING_DIM}]
        )
    """)
    conn.commit()
    conn.close()

@app.route("/")
def home():
    return redirect(url_for("ktp_upload"))

@app.route("/ktp_upload", methods=["GET", "POST"])
def ktp_upload():
    if request.method == "POST":
        file = request.files.get("ktp_image")
        if not file or file.filename == "":
            flash("Please select a KTP image.")
            return redirect(request.url)

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(file.filename))
        file.save(filepath)

        try:
            ocr_data, embedding = process_ktp(Path(filepath))
            nik = ocr_data.get("nik")
            name = ocr_data.get("nama") or ocr_data.get("name")

            if not nik or not name or embedding is None:
                flash("Failed to extract NIK, Name, or Face from KTP.")
                return redirect(request.url)

            conn = get_db()
            cursor = conn.cursor()
            
            cursor.execute("INSERT INTO ktp_users (nik, name) VALUES (?, ?)", (nik, name))
            user_id = cursor.lastrowid

            cursor.execute(
                "INSERT INTO ktp_embeddings (rowid, embedding) VALUES (?, ?)",
                (user_id, serialize_f32(embedding))
            )
            conn.commit()
            conn.close()

            flash(f"Saved! NIK: {nik} | Name: {name}")
        except sqlite3.IntegrityError:
            flash("Error: This NIK already exists in the database.")
        except Exception as e:
            flash(f"Error processing KTP: {str(e)}")
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)

        return redirect(url_for("ktp_upload"))

    return render_template("ktp_upload.html")


@app.route("/face_detect", methods=["GET", "POST"])
def face_detect():
    match_result = None
    if request.method == "POST":
        file = request.files.get("photo")
        if not file or file.filename == "":
            flash("Please upload a photo.")
            return redirect(request.url)

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(file.filename))
        file.save(filepath)

        try:
            query_embedding = get_face_embedding(Path(filepath))

            if query_embedding is None:
                flash("No face detected in the uploaded photo.")
                return redirect(request.url)

            conn = get_db()

            row = conn.execute("""
                SELECT 
                    u.nik, 
                    u.name, 
                    e.distance
                FROM ktp_embeddings e
                JOIN ktp_users u ON u.id = e.rowid
                WHERE e.embedding MATCH ?
                  AND k = 1
                ORDER BY e.distance
            """, (serialize_f32(query_embedding),)).fetchone()
            conn.close()

            if row:
                match_result = {
                    "nik": row["nik"],
                    "name": row["name"],
                    "distance": round(row["distance"], 4)
                }
            else:
                flash("Database is empty.")

        except Exception as e:
            flash(f"Error matching face: {str(e)}")
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)

    return render_template("face_detect.html", match=match_result)

if __name__ == "__main__":
    init_db()
    app.run(debug=True)