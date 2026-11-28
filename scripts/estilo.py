import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({
 "font.family":"Liberation Serif","mathtext.fontset":"stix","font.size":10.5,
 "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#444444","axes.linewidth":0.8,
 "axes.grid":True,"axes.grid.axis":"y","grid.color":"#e3e3e3","grid.linewidth":0.6,"axes.axisbelow":True,
 "xtick.color":"#333333","ytick.color":"#333333","axes.labelcolor":"#222222","text.color":"#222222",
 "legend.frameon":False,"legend.fontsize":9,"savefig.dpi":300,"savefig.bbox":"tight","savefig.pad_inches":0.04})
AZ="#257de0"; NA="#f47230"; AQ="#00b894"; GR="#bdbdbd"; GO="#7a7a7a"; TX="#222222"
ANCHO=0.42
def coma(v,d=1): return f"{v:.{d}f}".replace(".",",")
def guardar(fig,ruta): fig.tight_layout(); fig.savefig(ruta); plt.close(fig)
