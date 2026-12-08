"""Serve the offline viewer, or predict a real image on your target machine."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve', action='store_true', help='Serve files on loopback; does not run a model')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--checkpoint', help='Run target-machine inference and embed its actual output')
    parser.add_argument('--image', default=str(root/'assets/real_imagery/aircraft.png'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', default=str(root/'artifacts/demo'))
    args = parser.parse_args()
    if args.serve and args.checkpoint:
        parser.error('Choose --serve or --checkpoint separately')
    if args.serve:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), partial(SimpleHTTPRequestHandler, directory=str(root)))
        print(f'Viewer: http://127.0.0.1:{args.port}/demo.html', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    elif args.checkpoint:
        output = Path(args.output).resolve()
        if output.exists():
            raise FileExistsError('Choose a new demo output directory')
        subprocess.run([sys.executable,str(root/'run.py'),'predict','--checkpoint',args.checkpoint,
                        '--image',args.image,'--device',args.device,'--output',str(output/'prediction')], check=True)
        subprocess.run([sys.executable,str(root/'tools/embed_prediction.py'),'--image',args.image,
                        '--color',str(output/'prediction/color.png'),'--output',str(output/'demo.html')], check=True)
    else:
        print(f'Open {root / "demo.html"} in your browser, or use --serve.')


if __name__ == '__main__':
    main()
