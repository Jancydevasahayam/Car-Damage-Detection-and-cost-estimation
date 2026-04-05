import base64
import io
import json
import logging
import os
import smtplib
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from uuid import uuid4

from flask import Flask, jsonify, render_template, request, send_from_directory, url_for
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from utils import NO_VEHICLE_ERROR_MESSAGE, PredictionService


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
DATASET_DIR = BASE_DIR / "dataset"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
ASSESSMENTS_DIR = BASE_DIR / "outputs" / "assessments"
ENV_PATH = BASE_DIR / ".env"
SEVERITY_PRIORITY = {"Less Damage": 0, "Moderate Damage": 1, "Severe Damage": 2}
REQUIRED_SMTP_VARS = (
    "SMTP_HOST",
    "SMTP_PORT",
    "SMTP_USERNAME",
    "SMTP_PASSWORD",
    "SMTP_FROM_EMAIL",
)


def load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file(ENV_PATH)


def get_missing_smtp_settings():
    return [name for name in REQUIRED_SMTP_VARS if not os.getenv(name)]


def is_email_delivery_available() -> bool:
    return not get_missing_smtp_settings()


def build_batch_report(results, errors):
    if not results:
        return {
            "total_estimated_cost": 0.0,
            "highest_severity": None,
            "detected_parts": [],
            "detected_models": [],
            "successful_images": 0,
            "failed_images": len(errors),
        }

    highest_result = max(
        results,
        key=lambda item: SEVERITY_PRIORITY.get(item.get("severity"), -1),
    )
    detected_parts = sorted({item.get("damaged_part", "") for item in results if item.get("damaged_part")})
    detected_models = sorted({item.get("vehicle_model", "") for item in results if item.get("vehicle_model")})

    return {
        "total_estimated_cost": round(sum(item.get("estimated_cost", 0.0) for item in results), 2),
        "highest_severity": highest_result.get("severity"),
        "detected_parts": detected_parts,
        "detected_models": detected_models,
        "successful_images": len(results),
        "failed_images": len(errors),
    }


def normalize_contact_details(payload):
    user_name = " ".join((payload.get("user_name", "")).strip().split())
    phone_number = " ".join((payload.get("phone_number", "")).strip().split())
    car_number = " ".join((payload.get("car_number", "")).strip().split())
    email = " ".join((payload.get("email", "")).strip().split())

    if not user_name:
        raise ValueError("Please enter the user name before generating the report.")
    if not car_number:
        raise ValueError("Please enter the car number before generating the report.")
    if email and "@" not in email:
        raise ValueError("Please enter a valid email address.")

    return {
        "user_name": user_name,
        "phone_number": phone_number,
        "car_number": car_number.upper(),
        "email": email,
    }


def draw_wrapped_text(pdf, text, x, y, max_width, line_height=14):
    words = text.split()
    current_line = []

    for word in words:
        candidate = " ".join(current_line + [word])
        if pdf.stringWidth(candidate, "Helvetica", 10) <= max_width:
            current_line.append(word)
            continue

        pdf.drawString(x, y, " ".join(current_line))
        y -= line_height
        current_line = [word]

    if current_line:
        pdf.drawString(x, y, " ".join(current_line))
        y -= line_height

    return y


def generate_pdf_report(contact_details, vehicle_details, results, errors, report_summary):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"damage_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}.pdf"
    report_path = REPORTS_DIR / filename

    pdf = canvas.Canvas(str(report_path), pagesize=A4)
    width, height = A4
    y = height - 50

    pdf.setFillColor(colors.HexColor("#1c2430"))
    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(40, y, "Car Damage Inspection Report")
    y -= 28

    pdf.setFont("Helvetica", 10)
    pdf.setFillColor(colors.HexColor("#5b6776"))
    pdf.drawString(40, y, f"Generated on {datetime.now().strftime('%d %b %Y %I:%M %p')}")
    y -= 24

    pdf.setFillColor(colors.HexColor("#b85c38"))
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(40, y, "Car Details")
    y -= 18
    pdf.setFillColor(colors.black)
    pdf.setFont("Helvetica", 10)
    pdf.drawString(40, y, f"Car Number: {contact_details['car_number']}")
    y -= 14
    pdf.drawString(40, y, f"Brand: {vehicle_details['brand']}")
    y -= 14
    pdf.drawString(40, y, f"Model: {vehicle_details['vehicle_model']}")
    y -= 14
    y -= 24

    for index, item in enumerate(results, start=1):
        if y < 180:
            pdf.showPage()
            y = height - 50

        pdf.setFillColor(colors.HexColor("#b85c38"))
        pdf.setFont("Helvetica-Bold", 12)
        pdf.drawString(40, y, f"Image {index}: {item.get('filename', 'Uploaded Image')}")
        y -= 18

        try:
            if item.get("image_base64"):
                image_data = item["image_base64"].split(",", 1)[1]
                image_reader = ImageReader(io.BytesIO(base64.b64decode(image_data)))
                pdf.drawImage(image_reader, 40, y - 110, width=110, height=82, preserveAspectRatio=True, mask="auto")
        except Exception:
            pass

        pdf.setFillColor(colors.black)
        pdf.setFont("Helvetica", 10)
        text_x = 165
        block_top = y
        severity_percentage = item.get("severity_percentage")
        if severity_percentage is None:
            severity_percentage = float(item.get("confidence", 0) * 100.0)

        pdf.drawString(text_x, block_top, f"Severity Percentage: {severity_percentage:.2f}%")
        pdf.drawString(text_x, block_top - 14, f"Part Damaged: {item.get('damaged_part') or '-'}")
        pdf.drawString(text_x, block_top - 28, f"Repair Estimated Cost: Rs. {item.get('estimated_cost', 0):,.2f}")
        y -= 124

    if errors:
        if y < 120:
            pdf.showPage()
            y = height - 50

        pdf.setFillColor(colors.HexColor("#b85c38"))
        pdf.setFont("Helvetica-Bold", 12)
        pdf.drawString(40, y, "Unprocessed Images")
        y -= 18
        pdf.setFillColor(colors.black)
        pdf.setFont("Helvetica", 10)
        for item in errors:
            line = f"{item.get('filename', 'Image')}: {item.get('error', '-')}"
            y = draw_wrapped_text(pdf, line, 40, y, width - 80)
            if y < 80:
                pdf.showPage()
                y = height - 50

    pdf.save()
    return report_path


def store_assessment(owner_details, car_details, report_details) -> Path:
    ASSESSMENTS_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"assessment_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}.json"
    assessment_path = ASSESSMENTS_DIR / filename

    payload = {
        "owner_details": owner_details,
        "car_details": car_details,
        "report_details": report_details,
    }
    assessment_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return assessment_path


def send_report_email(email_address, report_path, contact_details, report_summary):
    smtp_host = os.getenv("SMTP_HOST")
    smtp_port = os.getenv("SMTP_PORT", "587")
    smtp_username = os.getenv("SMTP_USERNAME")
    smtp_password = os.getenv("SMTP_PASSWORD")
    smtp_from = os.getenv("SMTP_FROM_EMAIL")

    if not email_address:
        return {"sent": False, "message": "Add an email address to send the PDF report."}

    missing_smtp_settings = get_missing_smtp_settings()
    if missing_smtp_settings:
        return {
            "sent": False,
            "message": "Email delivery is not configured. Add "
            + ", ".join(missing_smtp_settings)
            + ".",
        }

    try:
        smtp_port = int(smtp_port)
    except ValueError:
        return {"sent": False, "message": "SMTP_PORT must be a valid number."}

    message = EmailMessage()
    message["Subject"] = f"Car Damage Report - {contact_details['car_number']}"
    message["From"] = smtp_from
    message["To"] = email_address
    message.set_content(
        "Your car damage report is attached.\n\n"
        f"Name: {contact_details['user_name']}\n"
        f"Car Number: {contact_details['car_number']}\n"
        f"Highest Severity: {report_summary.get('highest_severity') or '-'}\n"
        f"Estimated Total: Rs. {report_summary.get('total_estimated_cost', 0):,.2f}\n"
    )

    with report_path.open("rb") as report_file:
        message.add_attachment(
            report_file.read(),
            maintype="application",
            subtype="pdf",
            filename=report_path.name,
        )

    try:
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(smtp_username, smtp_password)
            server.send_message(message)
        return {"sent": True, "message": "Report emailed successfully."}
    except Exception as exc:  # pragma: no cover
        return {"sent": False, "message": f"Unable to send email: {exc}"}


def create_app() -> Flask:
    """Application factory for easier testing and deployment."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
    app.logger.setLevel(logging.INFO)

    damage_model_path = MODEL_DIR / "damage_model.keras"
    if not damage_model_path.exists():
        damage_model_path = MODEL_DIR / "damage_model.h5"

    prediction_service = PredictionService(
        damage_model_path=damage_model_path,
        cost_model_path=MODEL_DIR / "cost_model.keras",
        dataset_dir=DATASET_DIR,
    )

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/owner-details", methods=["GET"])
    def owner_details():
        return render_template("owner_details.html")

    @app.route("/vehicle-details", methods=["GET"])
    def vehicle_details():
        return render_template("vehicle_details.html")

    @app.route("/assessment-upload", methods=["GET"])
    def assessment_upload():
        return render_template("assessment_upload.html")

    @app.route("/results", methods=["GET"])
    def results_page():
        return render_template(
            "results.html",
            email_delivery_available=is_email_delivery_available(),
        )

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "status": "ok",
                "damage_model_loaded": prediction_service.damage_model_loaded,
                "cost_model_loaded": prediction_service.cost_model_loaded,
                "email_delivery_available": is_email_delivery_available(),
            }
        )

    @app.route("/predict", methods=["POST"])
    def predict():
        if "image" not in request.files:
            return jsonify({"success": False, "error": "No image file was uploaded."}), 400

        image_files = [image_file for image_file in request.files.getlist("image") if image_file.filename]
        if not image_files:
            return jsonify({"success": False, "error": "Please choose at least one image file."}), 400

        try:
            brand = request.form.get("brand", "")
            vehicle_model = request.form.get("vehicle_model", "")
            damaged_part = request.form.get("damaged_part", "")
            car_condition = request.form.get("car_condition", "")
            user_name = request.form.get("user_name", "")
            phone_number = request.form.get("phone_number", "")
            email = request.form.get("email", "")
            car_number = request.form.get("car_number", "")
            results = []
            errors = []

            for image_file in image_files:
                try:
                    image_bytes = image_file.read()
                    image_bgr, car_confidence = prediction_service.verify_vehicle_from_bytes(image_bytes)
                    result = prediction_service.predict_from_bgr(
                        image_bgr,
                        car_confidence=car_confidence,
                        brand=brand,
                        vehicle_model=vehicle_model,
                        damaged_part=damaged_part,
                        car_condition=car_condition,
                    )
                    results.append({"filename": image_file.filename, **result})
                except ValueError as exc:
                    message = str(exc)
                    # Stop immediately if the upload does not contain a vehicle,
                    # matching the camera behavior: (NO -> stop).
                    if message == NO_VEHICLE_ERROR_MESSAGE:
                        return (
                            jsonify(
                                {
                                    "success": False,
                                    "error": NO_VEHICLE_ERROR_MESSAGE,
                                    "error_code": "no_vehicle",
                                    "errors": [{"filename": image_file.filename, "error": NO_VEHICLE_ERROR_MESSAGE}],
                                }
                            ),
                            400,
                        )
                    errors.append({"filename": image_file.filename, "error": message})

            if not results and errors:
                primary_error = errors[0]["error"]
                # For "no vehicle" cases, keep the response clean and explicit.
                if any(item.get("error") == NO_VEHICLE_ERROR_MESSAGE for item in errors):
                    return (
                        jsonify(
                            {
                                "success": False,
                                "error": NO_VEHICLE_ERROR_MESSAGE,
                                "error_code": "no_vehicle",
                                "errors": errors,
                            }
                        ),
                        400,
                    )
                return jsonify({"success": False, "error": primary_error, "errors": errors}), 400

            report_summary = build_batch_report(results, errors)
            try:
                stored_results = [
                    {
                        "severity_percentage": item.get("severity_percentage")
                        if item.get("severity_percentage") is not None
                        else round(float(item.get("confidence", 0) * 100.0), 2),
                        "part_damaged": item.get("damaged_part") or "-",
                        "repair_estimated_cost": round(float(item.get("estimated_cost", 0.0)), 2),
                    }
                    for item in results
                ]
                store_assessment(
                    owner_details={
                        "user_name": user_name,
                        "phone_number": phone_number,
                        "email": email,
                    },
                    car_details={
                        "car_number": car_number,
                        "brand": brand,
                        "vehicle_model": vehicle_model,
                    },
                    report_details={
                        "results": stored_results,
                        "errors": errors,
                        "summary": report_summary,
                    },
                )
            except Exception as exc:  # pragma: no cover
                app.logger.warning("Unable to store assessment JSON file: %s", exc)

            return jsonify(
                {
                    "success": True,
                    "results": results,
                    "errors": errors,
                    "report": report_summary,
                    "total_images": len(image_files),
                    "processed_images": len(results),
                }
            )
        except ValueError as exc:
            app.logger.warning("Prediction request failed: %s", exc)
            return jsonify({"success": False, "error": str(exc)}), 400
        except Exception as exc:  # pragma: no cover
            app.logger.exception("Unexpected error while predicting upload")
            return jsonify({"success": False, "error": f"Unexpected server error: {exc}"}), 500

    @app.route("/predict_camera", methods=["POST"])
    def predict_camera():
        payload = request.get_json(silent=True) or {}
        image_data = payload.get("image")
        brand = payload.get("brand", "")
        vehicle_model = payload.get("vehicle_model", "")
        damaged_part = payload.get("damaged_part", "")
        car_condition = payload.get("car_condition", "")
        user_name = payload.get("user_name", "")
        phone_number = payload.get("phone_number", "")
        email = payload.get("email", "")
        car_number = payload.get("car_number", "")

        if not image_data:
            return jsonify({"success": False, "error": "No camera image data received."}), 400

        try:
            if "," in image_data:
                _, image_data = image_data.split(",", 1)

            image_bytes = base64.b64decode(image_data)
            image_bgr, car_confidence = prediction_service.verify_vehicle_from_bytes(image_bytes)
            result = prediction_service.predict_from_bgr(
                image_bgr,
                car_confidence=car_confidence,
                brand=brand,
                vehicle_model=vehicle_model,
                damaged_part=damaged_part,
                car_condition=car_condition,
            )
            try:
                stored_result = {
                    "severity_percentage": result.get("severity_percentage")
                    if result.get("severity_percentage") is not None
                    else round(float(result.get("confidence", 0) * 100.0), 2),
                    "part_damaged": result.get("damaged_part") or "-",
                    "repair_estimated_cost": round(float(result.get("estimated_cost", 0.0)), 2),
                }
                store_assessment(
                    owner_details={
                        "user_name": user_name,
                        "phone_number": phone_number,
                        "email": email,
                    },
                    car_details={
                        "car_number": car_number,
                        "brand": brand,
                        "vehicle_model": vehicle_model,
                    },
                    report_details={
                        "results": [stored_result],
                        "errors": [],
                        "summary": build_batch_report([result], []),
                    },
                )
            except Exception as exc:  # pragma: no cover
                app.logger.warning("Unable to store assessment JSON file: %s", exc)
            return jsonify({"success": True, **result})
        except ValueError as exc:
            app.logger.warning("Camera prediction failed: %s", exc)
            message = str(exc)
            payload = {"success": False, "error": message}
            if message == NO_VEHICLE_ERROR_MESSAGE:
                payload["error_code"] = "no_vehicle"
            return jsonify(payload), 400
        except Exception as exc:  # pragma: no cover
            app.logger.exception("Unexpected error while predicting camera image")
            return jsonify({"success": False, "error": f"Unexpected server error: {exc}"}), 500

    @app.route("/generate_report", methods=["POST"])
    def generate_report():
        payload = request.get_json(silent=True) or {}

        try:
            contact_details = normalize_contact_details(payload)
            vehicle_details = {
                "brand": payload.get("brand", "").strip(),
                "vehicle_model": payload.get("vehicle_model", "").strip(),
                "damaged_part": payload.get("damaged_part", "").strip(),
            }
            results = payload.get("results", []) or []
            errors = payload.get("errors", []) or []
            report_summary = payload.get("report") or build_batch_report(results, errors)

            if not results and not errors:
                raise ValueError("Run an assessment before generating the report.")

            report_path = generate_pdf_report(
                contact_details=contact_details,
                vehicle_details=vehicle_details,
                results=results,
                errors=errors,
                report_summary=report_summary,
            )
            report_url = url_for("download_report", filename=report_path.name, _external=True)

            delivery = {"sent": False, "message": "Report generated."}
            if payload.get("send_email"):
                delivery = send_report_email(
                    email_address=contact_details.get("email", ""),
                    report_path=report_path,
                    contact_details=contact_details,
                    report_summary=report_summary,
                )

            stored_results = [
                {
                    "severity_percentage": item.get("severity_percentage")
                    if item.get("severity_percentage") is not None
                    else round(float(item.get("confidence", 0) * 100.0), 2),
                    "part_damaged": item.get("damaged_part") or "-",
                    "repair_estimated_cost": round(float(item.get("estimated_cost", 0.0)), 2),
                }
                for item in results
            ]
            try:
                store_assessment(
                    owner_details={
                        "user_name": contact_details.get("user_name", ""),
                        "phone_number": contact_details.get("phone_number", ""),
                        "email": contact_details.get("email", ""),
                    },
                    car_details={
                        "car_number": contact_details.get("car_number", ""),
                        "brand": vehicle_details.get("brand", ""),
                        "vehicle_model": vehicle_details.get("vehicle_model", ""),
                    },
                    report_details={
                        "results": stored_results,
                        "errors": errors,
                        "report_filename": report_path.name,
                        "report_url": report_url,
                        "delivery": delivery,
                    },
                )
            except Exception as exc:  # pragma: no cover
                app.logger.warning("Unable to store assessment JSON file: %s", exc)

            return jsonify(
                {
                    "success": True,
                    "report_url": report_url,
                    "report_filename": report_path.name,
                    "delivery": delivery,
                }
            )
        except ValueError as exc:
            return jsonify({"success": False, "error": str(exc)}), 400
        except Exception as exc:  # pragma: no cover
            app.logger.exception("Unexpected error while generating report")
            return jsonify({"success": False, "error": f"Unexpected server error: {exc}"}), 500

    @app.route("/reports/<path:filename>", methods=["GET"])
    def download_report(filename):
        return send_from_directory(REPORTS_DIR, filename, as_attachment=True)

    @app.errorhandler(413)
    def handle_large_file(_error):
        return jsonify(
            {"success": False, "error": "Image is too large. Please upload a smaller file."}
        ), 413

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
