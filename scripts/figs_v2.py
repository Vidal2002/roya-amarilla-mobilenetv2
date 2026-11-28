import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estilo import *
import numpy as np, pandas as pd
R,F=sys.argv[1],sys.argv[2]
C=["0","R","MR","MRMS","MS","S"]
# ---- curvas
h=pd.read_csv(f"{R}/final_raw_seed42/historial.csv"); f2=h.epoca[h.fase==2].min()-0.5
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9))
for a,(tr,va,t) in zip(ax,[("loss_tr","loss_va","Pérdida"),("f1_tr","f1_va","F1 macro")]):
    a.plot(h.epoca,h[tr],color=AZ,lw=1.8,label="Entrenamiento"); a.plot(h.epoca,h[va],color=NA,lw=1.8,label="Validación")
    a.axvline(f2,ls="--",lw=0.8,c=GO); a.set_xlabel("Época"); a.set_title(t,fontsize=10.5)
    a.text(f2+0.3,a.get_ylim()[1]*0.98,"ajuste fino",fontsize=8,color=GO,va="top")
b=h.f1_va.idxmax(); ax[1].plot(h.epoca[b],h.f1_va[b],"o",ms=6,color=NA,mec="white",mew=1.5)
ax[1].annotate("mejor modelo",(h.epoca[b],h.f1_va[b]),xytext=(-6,10),textcoords="offset points",ha="right",fontsize=8.5,color=TX)
ax[0].legend(loc="upper right"); guardar(fig,f"{F}/fig_curvas.png")
# ---- matriz de confusión
M=sum(pd.read_csv(f"{R}/evidencia/matriz_6_seed{s}.csv",index_col=0).values for s in (42,43,44)); N=M/M.sum(1,keepdims=True)
fig,ax=plt.subplots(figsize=(4.8,4.1)); ax.grid(False)
im=ax.imshow(N,cmap="Blues",vmin=0,vmax=1)
for i in range(6):
    for j in range(6): ax.text(j,i,f"{coma(N[i,j],2)}\n({M[i,j]})",ha="center",va="center",fontsize=8,color="white" if N[i,j]>.5 else TX)
ax.set_xticks(range(6),C); ax.set_yticks(range(6),C); ax.set_xlabel("Nivel predicho"); ax.set_ylabel("Nivel real")
for s in ax.spines.values(): s.set_visible(False)
cb=fig.colorbar(im,ax=ax,fraction=0.046,pad=0.03); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8)
guardar(fig,f"{F}/fig_cm_final.png")
# ---- error ordinal + agrupación
d=np.zeros(6)
for i in range(6):
    for j in range(6): d[abs(i-j)]+=M[i,j]
p=d/d.sum()*100
ag=pd.read_csv(f"{R}/evidencia/agrupacion_por_semilla.csv"); a2=ag.groupby("esquema",sort=False).exactitud.agg(["mean","std"])*100
fig,ax=plt.subplots(1,2,figsize=(7.2,3.0))
ax[0].bar(range(6),p,width=ANCHO,color=[AZ,AZ,GR,GR,GR,GR])
for i,v in enumerate(p): ax[0].text(i,v+1.5,coma(v),ha="center",fontsize=8.5)
ax[0].set_xticks(range(6),[str(k) for k in range(6)]); ax[0].set_xlabel("Distancia entre nivel real y predicho"); ax[0].set_ylabel("Imágenes de prueba (%)"); ax[0].set_ylim(0,80)
lab=["6 niveles","4 grupos","3 grupos","2 grupos"]
ax[1].bar(range(4),a2["mean"],yerr=a2["std"],width=ANCHO,capsize=2.5,error_kw=dict(lw=0.8,ecolor=GO),color=[GR,AZ,AZ,AZ])
for i,v in enumerate(a2["mean"]): ax[1].text(i,v+4,coma(v),ha="center",fontsize=8.5)
ax[1].set_xticks(range(4),lab,fontsize=9); ax[1].set_ylabel("Exactitud (%)"); ax[1].set_ylim(0,110)
guardar(fig,f"{F}/fig_ordinal.png")
# ---- arquitecturas
lat=pd.read_csv(f"{R}/evidencia/latencia_resumen.csv"); lat=lat[lat.dispositivo=="cpu"].set_index("arquitectura")
acc={"mobilenet_v2":(67.4,1.0,"MobileNetV2"),"efficientnet_b0":(68.9,2.1,"EfficientNet-B0"),"densenet121":(66.9,1.2,"DenseNet121"),"resnet50":(67.0,1.7,"ResNet50")}
fig,ax=plt.subplots(figsize=(5.8,3.4)); ax.grid(True,axis="both")
off={"mobilenet_v2":(6,-18),"efficientnet_b0":(6,6),"densenet121":(-6,8),"resnet50":(6,-20)}
for (k,(a,e,n)),col in zip(acc.items(),[AZ,NA,AQ,GO]):
    r=lat.loc[k]; ax.errorbar(r.mediana_ms,a,yerr=e,fmt="o",ms=7,mec="white",mew=1.5,capsize=2.5,lw=0.8,color=col)
    ax.annotate(f"{n} ({coma(r.parametros_M)} M)",(r.mediana_ms,a),xytext=off[k],textcoords="offset points",fontsize=8.5,ha="left" if off[k][0]>0 else "right")
ax.set_xlabel("Latencia en CPU, mediana (ms por imagen)"); ax.set_ylabel("Exactitud (%)"); ax.set_xlim(0,145); ax.set_ylim(63,72)
guardar(fig,f"{F}/fig_arquitecturas.png")
# ---- protocolo
fig,ax=plt.subplots(figsize=(6.6,3.2))
n=["Por grupos\n(este trabajo)","Aleatoria\n(este trabajo)","MobileNet\n(Hayıt, 2021)","Xception\n(Hayıt, 2021)","DenseNet + SVM\n(Hayıt, 2023)"]
v=[68.4,87.3,87.6,91.2,92.4]; e=[0.5,0.7,0,0,0]
ax.bar(range(5),v,width=ANCHO,color=[AZ,NA,GR,GR,GR]); ax.errorbar([0,1],v[:2],yerr=e[:2],fmt="none",capsize=2.5,lw=0.8,ecolor=GO)
for i,x in enumerate(v): ax.text(i,x+2.2,coma(x),ha="center",fontsize=9)
ax.set_xticks(range(5),n,fontsize=8.8); ax.set_ylabel("Exactitud en prueba (%)"); ax.set_ylim(0,105)
guardar(fig,f"{F}/fig_protocolo.png")
# ---- campo
fig,ax=plt.subplots(figsize=(6.6,3.1)); x=np.arange(4); w=0.3
sens=[93.8,93.8,98.6,96.3]; spec=[23.5,99.0,98.5,96.2]
lb=["Sin adaptación\n(modelo de 6 niveles)","Ajuste fino,\ninicio ImageNet","Ajuste fino,\ninicio modelo de roya","Control de formato,\ninicio modelo de roya"]
ax.bar(x-w/2-0.01,sens,w,color=AZ,label="Sensibilidad (hojas con roya)"); ax.bar(x+w/2+0.01,spec,w,color=NA,label="Especificidad (hojas sin roya)")
for xs,vv in [(x-w/2,sens),(x+w/2,spec)]:
    for xi,z in zip(xs,vv): ax.text(xi,z+2,coma(z),ha="center",fontsize=8)
ax.set_xticks(x,lb,fontsize=8.6); ax.set_ylabel("Porcentaje (%)"); ax.set_ylim(0,120); ax.set_yticks(range(0,101,20))
ax.legend(ncol=2,loc="upper left",bbox_to_anchor=(0,1.04))
guardar(fig,f"{F}/fig_campo.png")
# ---- control de partición
fig,ax=plt.subplots(figsize=(6.8,3.6))
labels=["E3: RAW,\npor grupos","E9: aumentado,\npor grupos","E9: aumentado,\naleatoria","E5: aumentado,\naleatoria (90/10)"]
vals=[68.4,71.1,86.1,87.3]; sd=[0.5,1.3,0.3,0.7]
ax.bar(range(4),vals,yerr=sd,width=ANCHO,capsize=2.5,error_kw=dict(lw=0.8,ecolor=GO),color=[AZ,AZ,NA,NA])
for i,v in enumerate(vals): ax.text(i,v+sd[i]+1.2,coma(v),ha="center",va="bottom",fontsize=9)
def br(x0,x1,y,t):
    ax.plot([x0,x0,x1,x1],[y-1.5,y,y,y-1.5],color=GO,lw=0.8); ax.text((x0+x1)/2,y+1,t,ha="center",fontsize=8.5)
br(0,1,80,"+2,7 puntos (datos y balance)"); br(1,2,95,"+15,0 puntos (solo la partición)")
for i,t in [(1,"fuga 0,7 %"),(2,"fuga 39,2 %")]: ax.text(i,5,t,ha="center",color="white",fontsize=8.5)
ax.set_xticks(range(4),labels,fontsize=8.8); ax.set_ylabel("Exactitud en seis niveles (%)"); ax.set_ylim(0,105)
guardar(fig,f"{F}/fig_control_particion.png")
print("ok")
