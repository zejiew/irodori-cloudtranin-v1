"""Insert the cloud backend's messages into both Qt Linguist catalogs.

The .qm files are compiled from the .ts files, so this keeps them in step; running it twice
changes nothing (an existing source is left alone)."""

from __future__ import annotations

import sys
from pathlib import Path
from xml.sax.saxutils import escape

LOCALES = Path(__file__).resolve().parent.parent / "desktop" / "locales"

MESSAGES = {
    # ----- settings card -----
    "cloud.title": ("Cloud backend", "云端后端"),
    "cloud.use": ("Train and generate in the cloud", "在云端训练与生成"),
    "cloud.address": ("Server address", "服务器地址"),
    "cloud.address_hint": ("http://192.168.1.10:7863 or https://gpu.example.com", "http://192.168.1.10:7863 或 https://gpu.example.com"),
    "cloud.token": ("Access token", "访问令牌"),
    "cloud.token_hint": ("the secret the server was started with", "启动服务器时设置的密钥"),
    "cloud.poll": ("Check interval", "状态查询间隔"),
    "cloud.test": ("Test connection", "测试连接"),
    "cloud.testing": ("Contacting the cloud server…", "正在连接云端服务器…"),
    "cloud.test_ok": (
        "Connected. Device: {device}, PyTorch {version}.",
        "已连接。设备：{device}，PyTorch {version}。",
    ),
    "cloud.unreachable": ("The cloud server did not answer.", "云端服务器没有响应。"),
    "cloud.enabled_note": (
        "Training and generation run on the cloud server.",
        "训练与生成将在云端服务器上运行。",
    ),
    "cloud.disabled_note": (
        "This computer runs training and generation itself.",
        "训练与生成在本机运行。",
    ),
    "cloud.show_token": ("Show the token", "显示令牌"),
    "cloud.hide_token": ("Hide the token", "隐藏令牌"),
    "cloud.copy_token": ("Copy the token", "复制令牌"),
    "cloud.token_copied": ("Token copied.", "令牌已复制。"),
    "cloud.server_how_to": (
        "The server runs: python -m irodori_tts.cloud.server --host 0.0.0.0 --port 7863 "
        "--token <secret>. It needs a GPU and the same version of this application.",
        "服务器启动方式：python -m irodori_tts.cloud.server --host 0.0.0.0 --port 7863 "
        "--token <密钥>。服务器需要 GPU，并与本程序版本一致。",
    ),
    "cloud.address_required": ("Enter the cloud server address first.", "请先填写云端服务器地址。"),
    "cloud.running_on": ("Will run on {server}", "将在 {server} 上运行"),
    # ----- task and worker messages -----
    "cloud.bad_address": ("The cloud server address is not usable: {reason}", "云端服务器地址不可用：{reason}"),
    "cloud.archive_has_an_unsafe_path": (
        "The downloaded adapter names an unsafe path: {name}",
        "下载的适配器包含不安全的路径：{name}",
    ),
    "cloud.audio_missing_after_download": (
        "The audio did not arrive from the cloud server.",
        "音频未能从云端下载。",
    ),
    "cloud.base_needs_a_shape": (
        "Choose a base model for this cloud run.",
        "请为这次云端训练选择基础模型。",
    ),
    "cloud.choose_a_base": ("Choose a base model for this cloud run.", "请为这次云端训练选择基础模型。"),
    "cloud.creating_job": ("Handing the job to the cloud server…", "正在把任务交给云端服务器…"),
    "cloud.downloading_adapter": ("Downloading the trained adapter…", "正在下载训练好的适配器…"),
    "cloud.downloading_audio": ("Downloading the audio…", "正在下载音频…"),
    "cloud.downloading_result": ("Downloading the result…", "正在下载结果…"),
    "cloud.job_cancelled": ("The cloud job was stopped.", "云端任务已停止。"),
    "cloud.job_ended_unexpectedly": ("The cloud job ended as {state}.", "云端任务以 {state} 结束。"),
    "cloud.job_failed": ("The cloud job failed: {reason}", "云端任务失败：{reason}"),
    "cloud.job_state": ("Cloud job {state}: step {step} of {total}", "云端任务 {state}：第 {step} / {total} 步"),
    "cloud.no_adapter_returned": (
        "The cloud server returned no adapter for this run.",
        "云端服务器没有返回本次训练的适配器。",
    ),
    "cloud.no_job_to_continue": (
        "This run has no cloud job to continue; start a new training.",
        "这次训练没有可继续的云端任务，请开始新的训练。",
    ),
    "cloud.resuming_job": ("Continuing cloud job {id}…", "正在继续云端任务 {id}…"),
    "cloud.server_did_not_name_the_job": (
        "The cloud server accepted the job but did not name it.",
        "云端服务器接受了任务但没有返回编号。",
    ),
    "cloud.server_did_not_return_the_result": (
        "The cloud server returned no generation record.",
        "云端服务器没有返回生成记录。",
    ),
    "cloud.task_cancelled": ("The cloud task was stopped.", "云端任务已停止。"),
    "cloud.training_steps": ("Cloud training step {step} of {total}", "云端训练第 {step} / {total} 步"),
    "cloud.uploading_data": ("Uploading the training data…", "正在上传训练数据…"),
    "cloud.uploading_data_size": ("Uploading the training data ({size} MB)…", "正在上传训练数据（{size} MB）…"),
    "cloud.uploading_references": ("Uploading the reference audio…", "正在上传参考音频…"),
    "cloud.uploading_voice": ("Uploading the voice and its reference audio…", "正在上传音色与参考音频…"),
    "cloud.waiting_for_server": ("Waiting for the cloud server (job {id})…", "正在等待云端服务器（任务 {id}）…"),
    # ----- training page -----
    "training_page.start_training_cloud": ("Start training in the cloud", "开始在云端训练"),
    "training_page.preprocess_and_train_cloud": (
        "Preprocess and train in the cloud",
        "预处理并在云端训练",
    ),
}


def compiled(language: str) -> Path:
    return LOCALES / f"{language}.qm"


def ts_path(language: str) -> Path:
    return LOCALES / f"{language}.ts"


def insert(language: str) -> int:
    """Add the missing messages before the context's closing tag, keeping the file's own
    line endings (the catalogs use CRLF)."""
    path = ts_path(language)
    text = path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    index = 0 if language == "en" else 1
    added = 0
    block = []
    for key, values in MESSAGES.items():
        if f"<source>{key}</source>" in text:
            continue
        translated = escape(values[index], {'"': "&quot;"})
        block.append(
            newline.join(
                (
                    "    <message>",
                    f"      <source>{key}</source>",
                    f"      <translation>{translated}</translation>",
                    "    </message>",
                    "",
                )
            )
        )
        added += 1
    if not block:
        return 0
    marker = f"  </context>"
    position = text.rfind(marker)
    if position < 0:
        raise SystemExit(f"no context closing tag in {path}")
    text = text[:position] + "".join(block) + text[position:]
    path.write_bytes(text.encode("utf-8"))
    return added


def main() -> int:
    for language in ("en", "zh_CN"):
        count = insert(language)
        print(f"{language}: {count} message(s) added")
    return 0


if __name__ == "__main__":
    sys.exit(main())
