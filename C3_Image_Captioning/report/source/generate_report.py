"""Create the C3 IEEE-like two-column PDF from saved notebook values and local figures."""
from pathlib import Path
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.image import imread

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "C3_Image_Captioning/report/70175879_C3_Report.pdf"
FIG = ROOT / "C3_Image_Captioning/figures"
DISCLOSURE = (ROOT / "AI_DISCLOSURE.md").read_text(encoding="utf-8").split("\n\n",1)[1].strip()

plt.rcParams.update({"font.family":"serif", "font.size":10.0, "pdf.fonttype":42})
PAGE_W, PAGE_H = 8.27, 11.69
COL_Y, COL_H = .075, .785
COL_W = .415

class Column:
    def __init__(self, fig, x):
        self.fig=fig
        self.ax=fig.add_axes([x,COL_Y,COL_W,COL_H])
        self.ax.set_axis_off()
        self.y=.99
        self.x=x
    def section(self,title):
        self.ax.text(0,self.y,title,fontsize=10.0,fontweight="bold",va="top",transform=self.ax.transAxes)
        self.y-=.041
    def para(self,text,fontsize=10.0,width=47):
        text=text.replace(chr(0x2013),"-").replace(chr(0x2014),"-").replace(chr(0x00d7),"x").replace(chr(0x00b1),"+/-").replace(chr(0x2019),chr(39)).replace(chr(0x201c),chr(34)).replace(chr(0x201d),chr(34)).replace(chr(0x2026),"...").replace(chr(0x2192),"to")
        lines=[]
        for paragraph in text.split("\n"):
            lines.extend(textwrap.wrap(paragraph,width=width,break_long_words=False,break_on_hyphens=False) or [""])
        self.ax.text(0,self.y,"\n".join(lines),fontsize=fontsize,va="top",linespacing=1.2,transform=self.ax.transAxes)
        self.y-=len(lines)*.019+.016
    def table(self,caption,rows,col_widths=None,fontsize=7.4,height=None):
        self.para(caption,fontsize=7.5,width=51)
        n=len(rows)
        if height is None: height=.027*n+.018
        tab=self.ax.table(cellText=[r for r in rows[1:]],colLabels=rows[0],cellLoc="left",colLoc="left",bbox=[0,self.y-height,1,height],colWidths=col_widths)
        tab.auto_set_font_size(False); tab.set_fontsize(fontsize)
        for (r,c),cell in tab.get_celld().items():
            cell.set_edgecolor("#9AA4AE"); cell.set_linewidth(.35); cell.PAD=.035
            if r==0:
                cell.set_facecolor("#E8EEF4"); cell.set_text_props(weight="bold")
        self.y-=height+.02
    def image(self,path,caption,width_ratio=.98):
        im=imread(path)
        w=COL_W*width_ratio
        h=min(w*im.shape[0]/im.shape[1],.30)
        pos=self.ax.get_position()
        left=pos.x0+(COL_W-w)/2
        bottom=pos.y0+(self.y-h)*pos.height
        ia=self.fig.add_axes([left,bottom,w,h*pos.height])
        ia.imshow(im); ia.axis("off")
        self.y-=h+.01
        self.para(caption,fontsize=7.4,width=51)

def header(fig,page,subtitle=""):
    fig.text(.065,.965,"THE UNIVERSITY OF LAHORE  |  DEPARTMENT OF INTELLIGENT SYSTEMS  |  AI-101",fontsize=7.2,color="#334155")
    fig.text(.065,.925,"C3: Image Captioning with a CNN Encoder and an LSTM Decoder",fontsize=14.0,fontweight="bold")
    fig.text(.065,.900,"Ifrah  |  Roll No. 70175879  |  Section B  |  Fall 2026",fontsize=8.5)
    fig.text(.065,.880,"Repository: github.com/ifrahsiddiqui310/Ai-Assignment-1",fontsize=7.5)
    fig.lines.append(plt.Line2D([.065,.935],[.862,.862],transform=fig.transFigure,color="#526273",linewidth=.6))
    fig.lines.append(plt.Line2D([.5,.5],[COL_Y,.852],transform=fig.transFigure,color="#AAB3BC",linewidth=.45))
    if subtitle: fig.text(.935,.965,subtitle,fontsize=7,ha="right",color="#526273")

def new_page(pdf,page,label):
    fig=plt.figure(figsize=(PAGE_W,PAGE_H),facecolor="white")
    header(fig,page,label)
    cols=(Column(fig,.065),Column(fig,.52))
    pdf.savefig(fig,bbox_inches=None)
    plt.close(fig)
    return

OUT.parent.mkdir(parents=True,exist_ok=True)
with PdfPages(OUT) as pdf:
    # Page 1: required sections 1 through 5, in report order.
    fig=plt.figure(figsize=(PAGE_W,PAGE_H),facecolor="white"); header(fig,1,"REPORT")
    left,right=Column(fig,.065),Column(fig,.52)
    left.section("1. Introduction")
    left.para("Image captioning maps visual content to a short natural-language sequence, requiring a model to connect objects, actions and scene context. This work prepares an image-disjoint Flickr8k experiment and records training evidence for two CNN-LSTM captioners; the retained notebook supports data protocol and partial loss analysis, but not a measured caption-quality conclusion.")
    left.section("2. Problem Statement")
    left.para("Given an image x, learn a sequence model f(x) that generates a descriptive caption y. This is supervised image-to-text sequence-to-sequence learning. The primary metric is corpus BLEU-1 through BLEU-4 against five references per test image, with image-level separation required to prevent leakage.")
    left.section("3. Dataset Used")
    left.para("Flickr8k pairs Flickr photographs with five human-written captions per image. The assignment specifies the Kaggle distribution by adityajn105 [1]. Captions are lowercased, stripped of punctuation, and wrapped with <start> and <end>. No public notebook code was copied. Raw images and large cache/checkpoint files are excluded from this report package.")

    right.section("4. Dataset Statistics")
    right.para("The notebook records 8,091 images and 40,455 captions. Whole images are assigned to each split. Vocabulary counts are fit on training captions only; minimum frequency is five and reserved tokens are included in vocabulary size.")
    right.table("Table 1. Dataset and split statistics from saved notebook output.",[
        ["Property","Recorded value"],
        ["Images / captions","8,091 / 40,455"],
        ["Captions per image","5"],
        ["Train / val / test","6,000 / 1,000 / 1,091"],
        ["Vocabulary pre / post","7,486 / 2,570"],
        ["Min. freq. / max tokens","5 / 39"],
        ["Words mean / SD","10.82 / 3.77"],
        ["Words min / median / max","1 / 10 / 37"],
    ],height=.235)
    right.image(FIG/"caption_length_distribution.png","Fig. 1. Caption-length distribution in words, excluding special tokens.",width_ratio=.80)
    right.section("5. Methodology")
    right.section("5.1 Learning Setting")
    right.para("The required merge model uses frozen ImageNet ResNet-50 features, a dense image projection, word embeddings, an LSTM and a vocabulary prediction layer. The second model adds attention over the 7 x 7 spatial feature grid. The notebook records a cached tensor of shape 8,091 x 2,048 x 7 x 7 in float16.")
    pdf.savefig(fig); plt.close(fig)

    # Page 2: finish methodology, then report results, analysis and conclusion.
    fig=plt.figure(figsize=(PAGE_W,PAGE_H),facecolor="white"); header(fig,2,"RESULTS")
    left,right=Column(fig,.065),Column(fig,.52)
    left.section("5.2 Data Split Approach")
    left.para("Images are shuffled with seed 42 and split 6,000/1,000/1,091; all five captions remain together. Vocabulary frequency is computed on training captions only.")
    left.section("5.3 Parameter Settings")
    left.para("Both decoders use 256-dimensional embeddings, 512 hidden units, Adam at 0.001, batch size 128, at most 15 epochs, validation-loss early stopping (patience 3), and gradient clipping at 1.0. The saved runtime is Colab, Python 3.13.16, PyTorch 2.14.1+cu130, Tesla T4 GPU.")
    left.table("Table 2. Architecture and retained training logs.",[
        ["Model","Variation","Log"],
        ["Merge","Mean + dense","8 epochs"],
        ["Attention","Spatial attention","5 epochs"],
    ],height=.12,fontsize=7.2)
    left.para("Training time is absent. The attention run's completion is not established by the retained log.")
    left.section("6. Results and Analysis")
    left.para("The saved stream records minimum validation loss of 3.0057 for merge (epoch 5) and 2.9962 for spatial attention (epoch 5, last retained); merge loss rises to 3.0501 by epoch 8. These are training diagnostics, not caption scores.")
    left.table("Table 3. Values available in the saved notebook stream.",[
        ["Model","Min val. loss","Log"],
        ["Merge","3.0057 (epoch 5)","8 epochs"],
        ["Spatial attention","2.9962 (epoch 5)","5 epochs"],
        ["Test BLEU 1-4","Unavailable","No output"],
        ["Distinct words","Unavailable","No output"],
    ],height=.18,fontsize=7.15)

    right.section("6. Results and Analysis (continued)")
    right.image(FIG/"loss_curves_logged.png","Fig. 2. Saved training and validation cross-entropy: eight merge epochs and five attention epochs.")
    right.para("The test decoding cell has no saved output. BLEU-1 through BLEU-4 for greedy, beam-3 and beam-5, distinct-word counts, and six generated examples are unavailable and are not inferred from loss. The retained run therefore cannot establish whether beam search helps or produces generic captions, why captions repeat safe phrases, or which counting, colour, action and gender errors occur. The feature cache is recorded, but image-by-image cache provenance is not independently established.")
    right.section("7. Conclusion")
    right.para("The saved notebook establishes the image-level split, caption vocabulary and two decoder designs, with partial training logs on a Tesla T4. Test metrics, decoding comparisons and examples are absent, so caption quality and the effect of attention or beam width remain undetermined.")
    pdf.savefig(fig); plt.close(fig)

    # Page 3: disclosure and references may extend beyond the two pages of main content.
    fig=plt.figure(figsize=(PAGE_W,PAGE_H),facecolor="white"); header(fig,3,"DISCLOSURE & REFERENCES")
    left,right=Column(fig,.065),Column(fig,.52)
    left.section("8. AI Use Disclosure")
    left.para(DISCLOSURE,width=51)
    right.section("9. References")
    right.para("[1] H. Hodosh, P. Young, and J. Hockenmaier, 'Flickr8k: A collection of images and captions for developing and evaluating language description models,' Journal of Artificial Intelligence Research, vol. 47, pp. 853-899, 2013. Kaggle dataset: https://www.kaggle.com/datasets/adityajn105/flickr8k.")
    right.para("[2] K. He, X. Zhang, S. Ren, and J. Sun, 'Deep residual learning for image recognition,' in Proc. IEEE Conference on Computer Vision and Pattern Recognition, 2016.")
    right.para("[3] K. Xu et al., 'Show, attend and tell: Neural image caption generation with visual attention,' in Proc. International Conference on Machine Learning, 2015.")
    right.para("[6] PyTorch and Torchvision documentation, https://pytorch.org/.")
    right.para("[4] K. Papineni, S. Roukos, T. Ward, and W.-J. Zhu, 'BLEU: A method for automatic evaluation of machine translation,' in Proc. ACL, 2002.")
    right.para("[5] NLTK project, corpus_bleu documentation, https://www.nltk.org/.")
    pdf.savefig(fig); plt.close(fig)
print(OUT)
