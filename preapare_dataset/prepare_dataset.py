"""Encode bằng VVenC, decode bằng VTM rồi ghép prediction theo frame."""

import argparse
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import subprocess


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--platform', choices=('linux', 'windows'), required=True)
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--QP', type=int, default=37)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fps', type=int, default=50,
                        help='FPS dùng chung cho folder (mặc định: 50 theo MFQEv2)')
    parser.add_argument('--config', default=str(Path(__file__).resolve().parent / 'lowdelay_medium.cfg'))
    return parser


def encode_file(task):
    filename, args = task
    name, width, height, frames = re.match(r'^(.*)_(\d+)x(\d+)_(\d+)\.yuv$', filename).groups()
    stem = f'{name}_{width}x{height}_{frames}'
    input_file = os.path.join(args.input_dir, filename)
    bin_file = os.path.join(args.output_dir, f'QP{args.QP}_bin', f'{stem}.bin')
    img_dir = os.path.join(args.output_dir, f'QP{args.QP}_work', stem)
    os.makedirs(img_dir, exist_ok=True)
    recon_file = os.path.join(img_dir, 'encoder_recon.yuv')
    log_file = os.path.join(args.output_dir, f'QP{args.QP}_log', f'{stem}.encode.log')

    command = [
        args.encoder, '-c', args.config,
        '-i', input_file,
        '--InputBitDepth', '8',
        '--InputChromaFormat', '420',
        '--FrameSkip', '0',
        '--Size', f'{width}x{height}',
        '-fr', str(args.fps),
        '-b', bin_file,
        '--ReconFile', recon_file,
        '-f', frames,
        '-q', str(args.QP),
    ]
    print(f"Encoding: {filename}", flush=True)
    with open(log_file, 'w') as logfile:
        subprocess.run(command, stdout=logfile, stderr=subprocess.STDOUT, check=True)


def decode_file(task):
    """Decode một bitstream bằng VTM."""
    filename, args = task
    stem = os.path.splitext(filename)[0]
    input_file = os.path.join(args.output_dir, f'QP{args.QP}_bin', f'{stem}.bin')
    img_dir = os.path.join(args.output_dir, f'QP{args.QP}_work', stem)
    recon_file = os.path.join(img_dir, f'{stem}.yuv')
    log_file = os.path.join(args.output_dir, f'QP{args.QP}_log', f'{stem}.decode.log')

    command = [
        args.decoder,
        '-b', input_file,
        '-o', recon_file,
    ]
    print(f"Decoding: {filename}", flush=True)
    with open(log_file, 'w') as logfile:
        subprocess.run(command, stdout=logfile, stderr=subprocess.STDOUT, check=True)


def process_yuv_files(args):
    """Chạy lần lượt: encode song song → decode song song → ghép frame."""
    pattern = re.compile(r'^(.*)_(\d+)x(\d+)_(\d+)\.yuv$')
    files = sorted(filename for filename in os.listdir(args.input_dir)
                   if pattern.match(filename) and os.path.isfile(os.path.join(args.input_dir, filename)))
    if not files:
        raise ValueError('Không có file <name>_<width>x<height>_<frames>.yuv trong input-dir')

    for suffix in ('bin', 'log', 'work', 'lq', 'predicted'):
        os.makedirs(os.path.join(args.output_dir, f'QP{args.QP}_{suffix}'), exist_ok=True)

    # 1. Encode toàn bộ video, dùng pool như script cũ.
    tasks = [(filename, args) for filename in files]
    with mp.get_context('spawn').Pool(args.workers) as pool:
        pool.map(encode_file, tasks)

    # 2. Decode các bitstream vừa tạo.
    with mp.get_context('spawn').Pool(args.workers) as pool:
        pool.map(decode_file, tasks)

    # 3. Ghép prediction theo đúng thứ tự frame và đưa kết quả vào thư mục cuối.
    for filename in files:
        name, width, height, frames = pattern.match(filename).groups()
        stem = f'{name}_{width}x{height}_{frames}'
        img_dir = os.path.join(args.output_dir, f'QP{args.QP}_work', stem)
        pred_file = os.path.join(args.output_dir, f'QP{args.QP}_predicted', f'{stem}.yuv')
        with open(pred_file, 'wb') as outfile:
            for frame in range(int(frames)):
                yuv_file = os.path.join(img_dir, f'{stem}_{frame}_predicted.yuv')
                with open(yuv_file, 'rb') as infile:
                    shutil.copyfileobj(infile, outfile)

        recon_file = os.path.join(img_dir, f'{stem}.yuv')
        lq_file = os.path.join(args.output_dir, f'QP{args.QP}_lq', f'{stem}.yuv')
        shutil.copyfile(recon_file, lq_file)
        print(f'Done: {stem}', flush=True)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.input_dir = os.path.abspath(args.input_dir)
    args.output_dir = os.path.abspath(args.output_dir or os.path.dirname(args.input_dir))

    # Chọn bản Linux hoặc Windows theo args ở đầu chương trình.
    script_dir = Path(__file__).resolve().parent
    if args.platform == 'windows':
        args.encoder = str(script_dir / 'window/vvencFFapp.exe')
        args.decoder = str(script_dir / 'window/DecoderApp.exe')
    else:
        args.encoder = str(script_dir / 'linux/vvencFFapp')
        args.decoder = str(script_dir / 'linux/DecoderApp')

    # Chỉ giữ kiểm tra cơ bản trước khi chạy.
    if args.workers < 1 or args.fps < 1:
        parser.error('--workers và --fps phải lớn hơn 0')
    for path in (args.encoder, args.decoder, args.config):
        if not os.path.isfile(path):
            parser.error(f'Không tìm thấy file: {path}')
    if args.input_dir in (os.path.join(args.output_dir, f'QP{args.QP}_lq'),
                          os.path.join(args.output_dir, f'QP{args.QP}_predicted')):
        parser.error('Chọn output-dir khác để tránh ghi đè dữ liệu đầu vào')

    process_yuv_files(args)


if __name__ == '__main__':
    mp.freeze_support()
    main()
