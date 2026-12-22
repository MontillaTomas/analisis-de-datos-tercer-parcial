"""Registro de las investigaciones de VentasUsadas en MLflow."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from urllib.parse import urlsplit
from io import BytesIO
import base64
import hashlib
import json
import os
import re
import time
import unicodedata

import joblib
import numpy as np
import pandas as pd
from dotenv import dotenv_values

DIR = Path(__file__).resolve().parent
RES = DIR/'resultados'
ESP = 'segmentacion_espacial'
KM = 'radial_kmeans'
HD = 'radial_hdbscan'
PARTES = ['Train','Validation']
ARCHIVOS = {ESP:'', KM:'_Radial_KMeans', HD:'_Radial_HDBSCAN'}


def notebook(grupo):
    return json.loads((DIR/f'3_Clustering_Espacial{ARCHIVOS[grupo]}.ipynb').read_text('utf8'))['cells']


def figuras(celdas, *indices):
    return {f'graficos/celda_{i}_{j}.png':base64.b64decode(''.join(o['data']['image/png']))
            for i in indices for j,o in enumerate(celdas[i]['outputs']) if 'image/png' in o.get('data',{})}


def csv(f, **kw):
    return pd.read_csv(f, float_precision='round_trip', **kw)


def archivos(d, patron='*'):
    return {f.name:f for f in d.glob(patron) if f.suffix in {'.csv','.json','.png','.joblib','.npz'}}


def clave(k):
    k = unicodedata.normalize('NFKD',str(k)).encode('ascii','ignore').decode().lower()
    k = re.sub('[^a-z0-9]+','_',k.replace('%','pct')).strip('_')
    return {'k':'clusters','grupos':'clusters','sil':'silhouette','sil_original':'silhouette',
            'silhouette_original':'silhouette','macro':'silhouette_grupos','sil_grupos':'silhouette_grupos',
            'silhouette_clusters':'silhouette_grupos','ari_medio':'ari','ari_medio_completo':'ari',
            'ari_medio_comun':'ari_comun','ch':'calinski_harabasz','db':'davies_bouldin',
            'cobertura':'cobertura_pct','cobertura_final_pct':'cobertura_pct',
            'cantidad_de_clusters':'clusters','cantidad_de_propiedades':'n',
            'jaccard':'jaccard_medio','persistencia':'persistencia_media'}.get(k,k)


def ficha(nombre, etapa, algoritmo, metricas, ficheros, estado='alternativa',
          distancia='haversine', variables='lat,lon', escalado='radianes', replicas=10, **hiper):
    params = dict(algoritmo=algoritmo, variables=variables, distancia=distancia, escalado=escalado,
                  semilla_remuestreo=42, replicas=replicas, fraccion_train=0.8, reemplazo=False, **hiper)
    valores = {}
    for p, fila in metricas.items():
        for k,v in fila.items():
            if isinstance(v,(int,float,np.number)) and np.isfinite(v):
                valores[clave(p)+'.'+clave(k)] = float(v)
    if not valores:
        raise ValueError(nombre)
    return dict(nombre=nombre, etapa=etapa, estado=estado, params={k:str(v) for k,v in params.items()},
                metrics=valores, files=ficheros)


def paquete(run, destino):
    contenido = dict(run['files'])
    contenido['configuracion_run.json'] = json.dumps({k:v for k,v in run.items() if k!='files'},
                                                     ensure_ascii=False,indent=2,sort_keys=True).encode()
    contenido['metricas_run.csv'] = pd.Series(run['metrics'],name='valor').rename_axis('metrica').to_frame()
    with ZipFile(destino,'w') as z:
        for nombre,obj in sorted(contenido.items()):
            if isinstance(obj,Path):
                obj=obj.read_bytes()
            elif isinstance(obj,(pd.DataFrame,pd.Series)):
                obj=obj.to_csv(lineterminator='\n').encode()
            elif not isinstance(obj,bytes):
                buffer=BytesIO()
                joblib.dump(obj,buffer)
                obj=buffer.getvalue()
            z.writestr(ZipInfo(nombre),obj,compress_type=ZIP_DEFLATED)


def cliente():
    from src.tracking import _is_git_ignored_and_untracked
    env = DIR.parent/'.env'
    _is_git_ignored_and_untracked(env, DIR.parent)
    cfg = dotenv_values(env)
    uri = cfg['MLFLOW_TRACKING_URI'].rstrip('/')
    u = urlsplit(uri)
    if u.scheme!='https' or u.netloc!='dagshub.com' or not u.path.endswith('.mlflow'):
        raise ValueError('Se requiere el servidor MLflow de DagsHub')
    os.environ.update(MLFLOW_TRACKING_USERNAME=cfg.get('MLFLOW_TRACKING_USERNAME') or u.path.split('/')[1],
                      MLFLOW_TRACKING_PASSWORD=cfg.get('MLFLOW_TRACKING_PASSWORD') or cfg['DAGSHUB_USER_TOKEN'],
                      MLFLOW_DISABLE_AGENT_HINT='1',MLFLOW_HTTP_REQUEST_MAX_RETRIES='2')
    from mlflow import MlflowClient
    return MlflowClient(tracking_uri=uri)


def publicar(grupo, runs, trabajadores=5):
    import requests
    from urllib3.util.retry import Retry
    c = cliente()
    from mlflow.entities import Metric, Param, RunTag
    espacio = 'secondary_market/'+grupo
    exp = c.get_experiment_by_name(espacio)
    eid = exp.experiment_id if exp else c.create_experiment(espacio)
    previos = {}
    pagina = None
    while True:
        lote = c.search_runs([eid],max_results=1000,page_token=pagina)
        for r in lote:
            k = r.data.tags.get('config_id',r.data.tags.get('mlflow.runName'))
            if k in previos:
                raise ValueError(f'Run repetido en servidor: {k}')
            previos[k] = r
        pagina = lote.token
        if not pagina:
            break
    runs=list(runs)
    if len({r['nombre'] for r in runs})!=len(runs):
        raise ValueError('Configuraciones repetidas')

    def enviar(run):
        nombre = run['nombre']
        tags = {'config_id':nombre,'mlflow.runName':nombre,'mercado':'secondary_market',
                'investigacion':grupo,'etapa':run['etapa'],'estado':run['estado'],
                'definitiva':str(run['estado']=='definitiva').lower()}
        params, metrics = run['params'],run['metrics']
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'resultados.zip'
            paquete(run,path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            r = previos.get(nombre) or c.create_run(eid,tags=tags)
            rid = r.info.run_id
            def comparar(data):
                for k,v in params.items():
                    if k in data.params and data.params[k]!=v:
                        raise ValueError(f'{nombre}: parámetro incompatible {k}')
                for k,v in metrics.items():
                    if k in data.metrics and not np.isclose(data.metrics[k],v,rtol=1e-10,atol=1e-13):
                        raise ValueError(f'{nombre}: métrica incompatible {k}')
            comparar(r.data)
            now = int(time.time()*1000)
            ms=[Metric(k,v,now,0) for k,v in metrics.items() if k not in r.data.metrics]
            ps=[Param(k,v) for k,v in params.items() if k not in r.data.params]
            ts=[RunTag(k,v) for k,v in tags.items() if r.data.tags.get(k)!=v]
            if not r.data.tags.get('sha256'):
                ts.append(RunTag('sha256',digest))
            if ms or ps or ts:
                c.log_batch(rid,metrics=ms,params=ps,tags=ts)
            # Usar el proxy de artefactos de MLflow sin listar otros directorios.
            uri=c.tracking_uri.rstrip('/')
            ruta=urlsplit(r.info.artifact_uri)
            if ruta.scheme!='mlflow-artifacts' or ruta.netloc:
                raise ValueError('Proxy de artefactos no reconocido')
            endpoint=uri+'/api/2.0/mlflow-artifacts/artifacts'+ruta.path+'/'+path.name
            with requests.Session() as session:
                # Reintentar operaciones idempotentes del proxy ante errores transitorios.
                reintentos = Retry(total=5, backoff_factor=2, allowed_methods={'GET','PUT'},
                                   status_forcelist=[429,500,502,503,504])
                session.mount('https://',requests.adapters.HTTPAdapter(max_retries=reintentos))
                session.auth=(os.environ['MLFLOW_TRACKING_USERNAME'],os.environ['MLFLOW_TRACKING_PASSWORD'])
                if not r.data.tags.get('sha256') or r.info.status!='FINISHED':
                    resp=session.put(endpoint,data=path.read_bytes(),headers={'Content-Type':'application/zip'},timeout=180)
                    resp.raise_for_status()
                resp=session.get(endpoint,timeout=180)
                resp.raise_for_status()
                real=hashlib.sha256(resp.content).hexdigest()
                if real != (r.data.tags.get('sha256',digest) if r.info.status=='FINISHED' else digest):
                    raise ValueError(f'{nombre}: archivo distinto')
                with ZipFile(BytesIO(resp.content)) as remoto:
                    faltan = set(run['files']) - set(remoto.namelist())
                    if remoto.testzip():
                        raise ValueError(f'{nombre}: ZIP inválido')
                    if faltan:
                        # Completar el paquete inicial de asignaciones sin perder otros archivos.
                        with ZipFile(path) as local:
                            for f in remoto.namelist():
                                if f not in local.namelist() or remoto.read(f)!=local.read(f):
                                    raise ValueError(f'{nombre}: cambió el artefacto {f}')
                        session.put(endpoint,data=path.read_bytes(),headers={'Content-Type':'application/zip'},
                                    timeout=180).raise_for_status()
                        copia=session.get(endpoint,timeout=180)
                        copia.raise_for_status()
                        real=hashlib.sha256(copia.content).hexdigest()
                        if real!=digest:
                            raise ValueError(f'{nombre}: faltan archivos en DagsHub')
                if r.data.tags.get('sha256',real)!=real:
                    c.set_tag(rid,'sha256',real)
                    ts.append(RunTag('sha256',real))
                if r.info.status!='FINISHED':
                    resp=session.post(uri+'/api/2.0/mlflow/runs/update',timeout=120,
                                      json=dict(run_id=rid,status='FINISHED',end_time=int(time.time()*1000)))
                    resp.raise_for_status()
            nuevo = r if not (ms or ps or ts) and r.info.status=='FINISHED' else c.get_run(rid)
            comparar(nuevo.data)
            if not (params.keys()<=nuevo.data.params.keys() and metrics.keys()<=nuevo.data.metrics.keys()
                    and tags.items()<=nuevo.data.tags.items() and nuevo.data.tags.get('sha256')==real
                    and nuevo.info.status=='FINISHED'):
                raise RuntimeError(f'Verificación incompleta: {nombre}')
            print('Verificado',nombre,flush=True)
            return dict(run=nombre,id=rid,metricas=len(metrics),parametros=len(params),sha256=real)
    with ThreadPoolExecutor(max_workers=trabajadores) as pool:
        return pd.DataFrame(pool.map(enviar,runs))


def densidad():
    db=RES/'espacial_dbscan'
    hdb=RES/'espacial_hdbscan'
    for row in csv(db/'eps.csv').itertuples():
        k=int(row.min_samples)
        datos=csv(db/f'k{k}_metricas.csv',index_col=0)
        files=archivos(db,f'k{k}_*')
        files['configuracion.json']=db/'configuracion.json'
        if k==20:
            ref=csv(hdb/'DBSCAN/metricas.csv',index_col=0)
            datos=datos.combine_first(ref)
            files['control_hdbscan.csv']=hdb/'DBSCAN/metricas.csv'
        yield ficha(f'dbscan_haversine_ms{k}','global','DBSCAN',datos.to_dict(),files,
                    'componente' if k==20 else 'alternativa',min_samples=k,eps_rad=row.eps_rad,eps_m=row.eps_m)
    cfg=json.loads((hdb/'configuracion.json').read_text('utf8'))
    for i,(m,met) in cfg['ajustes'].items():
        d=hdb/f'set{i}'
        files=archivos(d)
        files['configuracion.json']=hdb/'configuracion.json'
        datos=csv(d/'metricas.csv',index_col=0).to_dict()
        datos['modelo']={'persistencia':csv(d/'distribucion.csv',header=[0,1],index_col=0).iloc[:,-1].mean()}
        yield ficha(f'hdbscan_haversine_s{i}','global','HDBSCAN',datos,
                    files,min_samples=cfg['min_samples'],min_cluster_size=m,cluster_selection_method=met,
                    cluster_selection_epsilon=0,prediction_data=True,dbcv_n=cfg['dbcv_n'])

def mixtos():
    d=RES/'fisico_espacial_dbscan'
    a=csv(d/'asignaciones.csv').set_index('id')
    pesos={'Baseline':0,'SET 1':.10,'SET 2':.25,'SET 3':.5,'SET 4':.75,'SET 5':1}
    c=notebook(ESP)
    mapas_db=list(figuras(c,24).values())
    mapas_km=list(figuras(c,30).values())
    with np.load(d/'referencia_kmeans.npz',allow_pickle=False) as f:
        ids=f['ids']
        etiquetas=f['labels']
    a=a.loc[ids]
    for metodo,tabla,cols in [
        ('DBSCAN',csv(d/'metricas_dbscan.csv'),['Set','m','ε']),
        ('KMeans',csv(RES/'segmentacion_espacial/metricas_kmeans.csv'),['Set','K'])]:
        for key,df in tabla.groupby(cols):
            s=key[0]
            j=list(pesos).index(s)
            w=pesos[s]
            fis='total_area,kitchen_area,floor,total_floors,ceiling_height,building_age,rooms_category,building_type,renovation,has_balcony'
            variables=','.join(filter(None,[fis if w<1 else '', 'lat,lon' if w else '']))
            datos=df.set_index('Partición').drop(columns=cols)
            asign=a[['Partición']].copy()
            if metodo=='DBSCAN':
                _,m,t=key
                hiper=dict(min_samples=m,eps=df.Radio.iloc[0],factor={'R':.9,'I':1.,'P':1.1}[t])
                nombre=f'dbscan_m{m}_{t}'
                asign['cluster']=a[f'{s} m{m} {t}']
                imagen=mapas_db[j]
            else:
                _,k=key
                hiper=dict(n_clusters=k,init='k-means++',n_init=30,max_iter=300,tol=.0001,random_state=42)
                nombre=f'kmeans_k{k}'
                asign['cluster']=etiquetas[k-2,j,0]
                datos['clusters']=k
                datos['cobertura_pct']=100.
                imagen=mapas_km[k-2]
            files={'asignaciones.csv':asign,'panel.png':imagen,'metricas.csv':datos,
                   'tamanos.csv':pd.crosstab(asign.cluster,asign.Partición)}
            yield ficha(f'fisico_espacial_{nombre}_{clave(s)}','fisico_espacial',metodo,datos.to_dict('index'),
                        files,distancia='euclidean',variables=variables,escalado='StandardScaler, one-hot y varianza unitaria por bloque; proyección ortográfica',
                        replicas=20,peso_espacial=w,peso_fisico=1-w,**hiper)


def perifericos():
    d=RES/'espacial_periferia'
    ref=RES/'espacial_periferia_18'
    for h in [1,4]:
        carpeta=d/'subdivisiones'/f'C{h}'
        for nombre,t in csv(carpeta/'comparacion.csv').groupby('Ajuste'):
            fila=t.iloc[0]
            datos=t.set_index('Partición').drop(columns=['Ajuste','min_samples','eps_m','eps_rad','Aceptado'])
            yield ficha(f'periferia_C{h}_{nombre}','subdivision','DBSCAN',datos.to_dict('index'),
                        archivos(carpeta/nombre) | {'codos.png':carpeta/'k_distancias.png'},
                        'componente' if fila.eps_m==750 else 'alternativa',
                        padre=h,min_samples=int(fila.min_samples),eps_m=fila.eps_m,eps_rad=fila.eps_rad)
    for k,carpeta in [(16,d),(18,ref)]:
        datos={}
        for p in PARTES:
            t=csv(ref/f'comparacion_{p}.csv',index_col=0)[str(k)].to_dict()
            ii=csv(carpeta/f'clusters_{p}.csv')
            datos[p]=dict(t,clusters=k,jaccard=ii.jaccard.mean(),silhouette_grupos=ii.silhouette.mean())
        cfg=json.loads((ref/'configuracion.json').read_text('utf8'))
        yield ficha(f'periferia_{k}','periferia','DBSCAN',datos,archivos(carpeta),
                    'componente' if k==18 else 'alternativa',min_samples=20,eps_rad=cfg['eps_original_rad'],
                    **({'eps_local_m':750,'padres':'C1,C4'} if k==18 else {}))

def panel(z,y,titulo):
    from matplotlib.figure import Figure
    fig=Figure(figsize=(9,4),layout='constrained')
    a,b=fig.subplots(1,2)
    a.scatter(z.lon,z.lat,c=y,cmap='tab20',s=2)
    a.set(xlabel='Longitud',ylabel='Latitud',aspect=1.78)
    valores,n=np.unique(y,return_counts=True)
    b.bar(valores,n,color='#166b80')
    b.set(xlabel='Grupo (−1 indica ruido)',ylabel='Anuncios')
    fig.suptitle(titulo+' · Validation')
    buf=BytesIO()
    fig.savefig(buf,format='png',dpi=110)
    return buf.getvalue()


def radiales(grupo,g):
    c=notebook(grupo)
    km=grupo==KM
    elegido=g['K' if km else 'mejor']
    assert elegido==(5 if km else 'H13')
    train,val=g['train'],g['val']
    for k,r in g['resultados'].items():
        es_final=k==elegido
        partes=g['final'] if es_final else {'Validation':r}
        files={}
        datos={}
        if km:
            centros,reps=g['modelos'][k]
            cortes=(centros[:-1]+centros[1:])/2
            files['modelo.joblib']=dict(centros=centros,cortes=cortes,lado='right',replicas=reps)
            files['limites_km.csv']=pd.DataFrame(dict(centro=centros,desde=np.r_[0,cortes],hasta=np.r_[cortes,np.inf]),index=r[1].index)
            params=dict(n_clusters=k,n_init=50,init='k-means++',max_iter=300,random_state=42,
                        algorithm='lloyd',semillas_replicas='43-52',centro=g['centro'].tolist())
            yt=np.searchsorted(cortes,train.to_center_km,side='right')+1
            yv=r[2]+1
            nombre=f'kmeans_radial_k{k}'
        else:
            m,s,met=g['grilla'][k]
            params=dict(min_cluster_size=m,min_samples=s,cluster_selection_method=met,
                        prediction_data=True,approx_min_span_tree=False,core_dist_n_jobs=1)
            modelo,orden=g['bases'][k]
            files['modelo.joblib']=(modelo,orden)
            yt=np.array([orden[h] for h in modelo.labels_])
            yv=r[2].anillo.str.replace('R','').astype(int).to_numpy()
            nombre=f'hdbscan_radial_{k}'
        files['mapa.png']=panel(val,yv,nombre)
        files['train_ajuste.csv']=pd.DataFrame({'grupo':yt},index=train.index)
        for p,t in partes.items():
            fila=dict(t[0])
            fila['Cobertura']*=100
            if km:
                fila.update(clusters=k,Jaccard=t[1].Jaccard.mean())
                ix={'Train':train.index,'Validation':val.index}.get(p)
                if ix is None:
                    test=csv(DIR/'data/usadasTest.csv',usecols=['id']).id
                    ix=pd.Index(test) if p=='Test' else train.index.append([val.index,pd.Index(test)])
                z=pd.DataFrame({'anillo':t[1].index.to_numpy()[t[2]],'silhouette':t[3]},index=ix)
                files[f'{p}/ari.csv']=pd.Series(t[5],name='ARI')
            else:
                z=t[2][['anillo','silhouette']]
                fila['N']=len(z)
                files[f'{p}/jaccard.csv']=t[4]
                files[f'{p}/ari.csv']=pd.Series(t[3],name='ARI')
            datos['Total' if p=='Unificado' else p]=fila
            files[f'{p}/individuales.csv']=t[1]
            files[f'{p}/asignaciones.csv']=z
        if es_final:
            files.update(figuras(c,*([4,11,13,16] if km else [13,14,20,22])))
        yield ficha(nombre,grupo,'KMeans' if km else 'HDBSCAN',datos,files,
                    'definitiva' if es_final else 'alternativa',distancia='euclidean',
                    variables='to_center_km',escalado='sin escalar (km)',**params)


def controles(g):
    from sklearn.cluster import DBSCAN
    from sklearn.metrics import adjusted_rand_score, silhouette_samples
    from sklearn.neighbors import KDTree
    train,val=g['train'],g['val']
    t,v=train.to_center_km.to_numpy(),val.to_center_km.to_numpy()
    ref=g['resultados']['H13'][2].anillo.str.replace('R','').astype(int).to_numpy()
    for eps in [.02,.05,.1,.15,.2,.3,.5,.7]:
        for ms in [10,20,50]:
            def ajustar(x):
                db=DBSCAN(eps=eps,min_samples=ms,algorithm='kd_tree').fit(x[:,None])
                d,i=KDTree(db.components_).query(v[:,None])
                return db,np.where(d[:,0]<=eps,db.labels_[db.core_sample_indices_[i[:,0]]],-1)
            db,y=g['modelos_control'][eps,ms]
            grupos=np.unique(y[y>=0])
            m=dict(clusters=len(grupos),cobertura_pct=100*(y>=0).mean(),ari_h13=adjusted_rand_score(ref,y))
            for i in range(1,5):
                m[f'J_R{i}']=max((((ref==i)&(y==j)).sum()/((ref==i)|(y==j)).sum() for j in grupos),default=0)
            files={'modelo.joblib':db,'Train.csv':pd.Series(db.labels_,index=train.index,name='cluster'),
                   'Validation.csv':pd.Series(y,index=val.index,name='cluster')}
            extra={}
            if eps==.15 and ms==10:
                rng=np.random.default_rng(42)
                ari,jac=[],[]
                for _ in range(10):
                    if 'rdb' in g:
                        z=g['rdb'].iloc[:,_].to_numpy()
                        z=np.where(z<0,-1,z-1)
                    else:
                        _,z=ajustar(t[rng.choice(len(t),int(.8*len(t)),replace=False)])
                    ari.append(adjusted_rand_score(y,z))
                    jac.append([max((((y==i)&(z==j)).sum()/((y==i)|(z==j)).sum()
                                     for j in np.unique(z[z>=0])),default=0) for i in grupos])
                m.update(ari=np.mean(ari),jaccard=np.mean(jac),
                         silhouette=silhouette_samples(v[y>=0,None],y[y>=0],metric='manhattan').mean())
                files['jaccard.csv']=pd.DataFrame(jac,columns=grupos)
                extra['evaluacion']='distancia absoluta 1D'
            original=g['contrastes'].set_index(['eps','MS']).loc[eps,ms]
            np.testing.assert_allclose([m['clusters'],m['cobertura_pct'],m['ari_h13']],
                                       [original.K,100*original.Cobertura,original.ARI_H13])
            nombre=f'control_dbscan_eps{eps}_ms{ms}'
            files['mapa.png']=panel(val,y,nombre)
            files['limites.csv']=pd.DataFrame({'radio':v,'grupo':y}).groupby('grupo').radio.agg(['min','median','max','size'])
            run=ficha(nombre,'contraste_H13','DBSCAN',{'Validation':m},files,distancia='euclidean',
                      variables='to_center_km',escalado='sin escalar (km)',eps=eps,min_samples=ms,algorithm='kd_tree',**extra)
            if not extra:
                for key in ['replicas','semilla_remuestreo','fraccion_train','reemplazo']:
                    del run['params'][key]
            yield run

def territorio(g):
    d=RES/'espacial_final'
    cfg=json.loads((d/'configuracion.json').read_text('utf8'))
    datos=g['comparacion'].to_dict()
    for p,m in datos.items():
        detalle=g['individuales'] if p=='Total' else csv(d/f'metricas_individuales_{p}.csv')
        m['jaccard']=detalle.jaccard.mean()
        assert len(detalle)==m['clusters']==28
    files=archivos(d) | figuras(notebook(ESP),51,53,56,38,42)
    for k in ['comparacion','individuales','ari_replicas','jaccard_replicas','por_id']:
        files[f'total/{k}.csv']=g[k]
    return ficha('territorial_18_perifericos_10_urbanos','territorial','DBSCAN + KMeans',
                 datos,files,'definitiva',distancia='haversine + euclidean',
                 escalado='radianes + proyección local (m)',perifericos=18,urbanos=10,
                 eps_rad=cfg['dbscan']['eps_original_rad'],eps_local_rad=cfg['dbscan']['eps_local_rad'],
                 min_samples=20,**cfg['urbano']['parametros'])


def urbanos(g):
    from sklearn.cluster import DBSCAN
    u=g['urbano']
    modelos=g['capturas']
    fuente=csv(RES/'espacial_urbano/metricas_kmeans.csv').set_index(['K','Partición'])
    for alg,(tabla,detalle,etiquetas) in g['estudio'].items():
        for i,y in etiquetas.items():
            nombre=f'urbano_{clave(alg)}_{i:02}'
            elegido=alg=='K-Means' and i==10
            datos=tabla.loc[i].to_dict('index')
            files={}
            for p,z in u.items():
                t=detalle[i,p]
                files[f'asignaciones_{p}.csv']=z[['id']].assign(cluster=y[p]).set_index('id')
                files[f'metricas_{p}.csv']=t
                datos[p].update(jaccard=t.Jaccard.mean(),ruido_pct=100*(y[p]<0).mean())
                if alg=='K-Means':
                    row=fuente.loc[i,p]
                    for col in ['WCSS/TSS','Dunn','ARI medio','Davies-Bouldin','Calinski-Harabasz']:
                        np.testing.assert_allclose(datos[p][col],row[col],rtol=1e-8)
                    datos[p].update(row[['WCSS (m²)','Reducción (pp)','Menor grupo (%)']].to_dict())
                    if elegido:
                        original=csv(RES/f'espacial_urbano/k10/asignaciones_{p}.csv').set_index('id')
                        np.testing.assert_array_equal(original.loc[z.id,'grupo'],y[p])
            if alg=='DBSCAN':
                k,f,eps=g['plan'][i-1]
                params=dict(min_samples=k,factor=f,eps_rad=eps,dbcv_n=3500,algorithm='ball_tree')
                modelo=g.get('modelos_db',{}).get((k,eps))
                if modelo is None:
                    modelo=DBSCAN(min_samples=k,eps=eps,metric='haversine',algorithm='ball_tree').fit(
                        np.ascontiguousarray(np.deg2rad(u['Train'][['lat','lon']].to_numpy())))
                np.testing.assert_array_equal(modelo.labels_,y['Train'])
            elif alg=='HDBSCAN':
                tam,met=g['config'][i]
                params=dict(min_samples=10,min_cluster_size=tam,cluster_selection_method=met,
                            alpha=1.,cluster_selection_epsilon=0.,prediction_data=True,dbcv_n=3500)
                modelo=g['modelos'][i]
                datos['modelo']={'persistencia':modelo.cluster_persistence_.mean()}
            else:
                modelo=modelos[alg][i]
                params=dict(n_clusters=i,random_state=42,max_iter=300,escalado='proyección local (m)')
                if alg=='K-Means':
                    params.update(n_init=50,init='k-means++',algorithm='lloyd',distancia='euclidean')
                    files['centroides.csv']=pd.DataFrame(modelo.cluster_centers_,columns=['x_m','y_m'])
                else:
                    params.update(muestras_clara=10,tamano=2000,distancia='manhattan')
                    files['medoides.csv']=pd.DataFrame(modelo.medoides,columns=['x_m','y_m'])
            files['modelo.joblib']=modelo
            files['mapa.png']=panel(u['Validation'],y['Validation'],nombre)
            if elegido:
                cells=json.loads(next((DIR/'Urbano').glob('3*.ipynb')).read_text('utf8'))['cells']
                files.update(figuras(cells,20,21,22,31))
                files['detalle_validacion.csv']=RES/'espacial_urbano/k10/metricas_individuales_Validation.csv'
            yield ficha(nombre,'nucleo_urbano',alg,datos,files,'componente' if elegido else 'alternativa',**params)


def recuperar_resultados():
    """Reponer sólo entradas ausentes de la revisión anterior a la reorganización."""
    import subprocess
    revision='a0eb53765b1d8dd0c884887f4afcfd4308da6252'
    if all((RES/f).exists() for f in ['espacial_final/configuracion.json','espacial_dbscan/k20_Train.csv',
                                      'fisico_espacial_dbscan/referencia_kmeans.npz','espacial_urbano/metricas_kmeans.csv']):
        return
    with TemporaryDirectory() as tmp:
        ruta=Path(tmp)/'datos.zip'
        subprocess.run(['git','archive','--format=zip','--output='+str(ruta),revision,
                        'VentasUsadas/resultados'],cwd=DIR.parent,check=True)
        with ZipFile(ruta) as z:
            for item in z.infolist():
                f=DIR.parent/item.filename
                if (item.is_dir() or f.exists() or 'paquetes' in f.parts
                        or not f.resolve().is_relative_to(RES.resolve())):
                    continue
                f.parent.mkdir(parents=True,exist_ok=True)
                with f.open('xb') as destino:
                    destino.write(z.read(item))


def modelos_mixtos(g):
    """Reconstruir sólo el ajuste de Train y contrastar cada predicción guardada."""
    from sklearn.cluster import KMeans
    from scipy.spatial.distance import cdist
    from threadpoolctl import threadpool_limits
    from sklearn.neighbors import NearestNeighbors
    runs=list(mixtos())
    ids=g['partes']
    for s,w in g['pesos'].items():
        X=g['espacio'](w)
        t,v=X.values()
        mask=np.ptp(t,axis=0)>0
        nn=NearestNeighbors(algorithm='kd_tree',metric='euclidean').fit(t[:,mask])
        familiares=[r for r in runs if r['nombre'].endswith('_'+clave(s))]
        distancias={}
        for run in familiares:
            params=run['params']
            y=run['files']['asignaciones.csv'].cluster
            if params['algoritmo']=='KMeans':
                with threadpool_limits(limits=1):
                    modelo=KMeans(n_clusters=int(params['n_clusters']),**g['parametros']).fit(t)
                    for p,a in X.items():
                        np.testing.assert_array_equal(modelo.predict(a),y.loc[ids[p]])
                run['files']['modelo.joblib']=modelo
                run['files']['centroides.csv']=pd.DataFrame(modelo.cluster_centers_,columns=[*g['fis'].columns,'E','N'])
            else:
                m,eps=int(params['min_samples']),float(params['eps'])
                if m not in distancias:
                    distancias[m]=nn.kneighbors(t[:,mask],n_neighbors=m)[0][:,-1]
                core=distancias[m]<=eps
                # Resolver empates numéricos con la misma distancia del grafo publicado.
                frontera=np.flatnonzero(np.isclose(distancias[m],eps,atol=1e-12,rtol=0))
                for j in range(0,len(frontera),128):
                    ix=frontera[j:j+128]
                    core[ix]=(cdist(t[ix][:,mask],t[:,mask])<=eps).sum(1)>=m
                yt=y.loc[ids['Train']].to_numpy()
                assert (yt[core]>=0).all()
                pred=np.full(len(v),-1)
                if core.any():
                    d,j=NearestNeighbors(n_neighbors=1,algorithm='kd_tree').fit(t[core][:,mask]).kneighbors(v[:,mask])
                    pred=np.where(d[:,0]<=eps,yt[core][j[:,0]],-1)
                esperado=y.loc[ids['Validation']].to_numpy()
                # El árbol y el grafo disperso pueden ordenar empates de forma distinta.
                # Verificar la pertenencia al conjunto de mínimos sin alterar etiquetas.
                for i in np.flatnonzero(pred!=esperado):
                    ds=cdist(v[i:i+1,mask],t[core][:,mask])[0]
                    opciones=yt[core][ds==ds.min()] if len(ds) and ds.min()<=eps else [-1]
                    if esperado[i] not in opciones:
                        raise ValueError(f'Predicción incompatible para {ids["Validation"][i]}')
                run['files']['modelo.joblib']=dict(eps=eps,min_samples=m,mask=mask,
                    id_nucleo=ids['Train'][core].to_numpy(),cluster=yt[core],componentes=t[core][:,mask])
            yield run
