"""Create a standalone real-image viewer containing one actual model result.

This tool only embeds existing files; it does not run a model or compute scores.
"""
import argparse
import base64
import io
import json
from pathlib import Path
import re
from PIL import Image


def png_data(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True)
    parser.add_argument('--color', required=True, help='Actual prediction color.png')
    parser.add_argument('--output', default='artifacts/real_prediction_demo.html')
    args = parser.parse_args()
    image, color = Image.open(args.image).convert('RGB'), Image.open(args.color).convert('RGB')
    if image.size != color.size:
        raise ValueError('Original image and prediction dimensions differ')
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    root = Path(__file__).resolve().parents[1]
    html = (root/'demo.html').read_text(encoding='utf-8')
    payload = json.dumps({'samples':[{'id':'user','name':'User input and imported prediction',
                                      'image':png_data(image),'prediction':png_data(color)}]}).replace('<', '\\u003c')
    pattern = r'(<script id="demo-data" type="application/json">).*?(</script>)'
    html, count = re.subn(pattern, lambda m:m[1]+payload+m[2], html, count=1, flags=re.S)
    if count != 1:
        raise ValueError('Viewer payload marker missing')
    html = html.replace("sample.name+' · article Figure 9'", "sample.name+' · user-provided files'")
    html = html.replace('5 real-image examples','Imported input and prediction')
    html = html.replace('Explore real sonar imagery from the article and compare your trained model\'s segmentation with the original input.',
                        'Compare the supplied input image with your actual trained-model segmentation.')
    html = html.replace('Imagery: Figure 9, PDF page 9, Wang et al., IEEE TGRS (2022),',
                        'Viewer background: Wang et al., IEEE TGRS (2022),')
    html = html.replace('Figure crops retain the article\'s rights and are excluded from the code\'s MIT license.',
                        'The embedded input and prediction were supplied by the user; their respective rights apply.')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
