"""Estabilidad de la etapa global que proporciona las réplicas de la periferia.

Las dos rutinas conservan el muestreo de todo Train y la asignación original.
La importación no ajusta modelos ni escribe archivos. La lectura de los
resultados regionales no requiere invocar reproducir_estabilidad().
"""
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.base import clone
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score


def reproducir_estabilidad():
    """Regenera los archivos de estabilidad originales de 16 y 18 grupos.

    Requiere las asignaciones de la etapa global y la subdivisión ya guardada.
    Sobrescribe los CSV de réplicas, estabilidad, ramas y Jaccard.
    """
    raiz = Path(__file__).resolve().parent / "resultados"
    base = raiz / "espacial_dbscan"
    destino = raiz / "espacial_periferia"
    salida18 = raiz / "espacial_periferia_18"
    cfg = json.loads((base / "configuracion.json").read_text(encoding="utf8"))
    original = joblib.load(base / "k20_modelo.joblib")
    assert original.min_samples == 20 and original.metric == "haversine"
    assert original.eps == cfg["eps"]["20"]["eps_rad"]
    radio = cfg["radio_km"] * 1000
    grupos = np.arange(1, 17)
    ids18 = [i for i in grupos if i not in (1, 4)] + [17, 18, 19, 20]
    datos, p18 = {}, {}
    for p in ("Train", "Validation"):
        z = pd.read_csv(base / f"k20_{p}.csv", float_precision="round_trip")
        datos[p] = z
        p18[p] = pd.read_csv(salida18 / f"asignaciones_{p}.csv", usecols=["id","grupo18"])
        assert p18[p].id.tolist() == z.loc[z.cluster.gt(0), "id"].tolist()
    T, V = (np.ascontiguousarray(np.deg2rad(z[["lat","lon"]].to_numpy())) for z in datos.values())
    np.testing.assert_array_equal(original.labels_, datos["Train"].cluster)
    np.testing.assert_array_equal(original.components_, T[original.core_sample_indices_])

    def predecir(modelo):
        nn = NearestNeighbors(n_neighbors=1,metric='haversine',algorithm='ball_tree').fit(modelo.components_)
        d,j = nn.kneighbors(V)
        etiqueta = modelo.labels_[modelo.core_sample_indices_[j[:,0]]]
        return np.where(d[:,0]<=modelo.eps,etiqueta,-1)

    def asignar18(modelo,x):
        if len(x)==0 or len(modelo.components_)==0:
            return np.full(len(x),-1,dtype=int)
        nn = NearestNeighbors(n_neighbors=1,metric='haversine',algorithm='ball_tree').fit(modelo.components_)
        d,j = nn.kneighbors(x)
        return np.where(d[:,0]<=modelo.eps,modelo.labels_[modelo.core_sample_indices_[j[:,0]]],-1)

    def remuestreo():
        rng = np.random.default_rng(42)
        globales,detalle,asignaciones = [],[],[]
        for rep in range(1,11):
            idx = rng.choice(len(T),round(.8*len(T)),replace=False)
            assert len(np.unique(idx))==26434
            modelo = clone(original).fit(T[idx])
            referencia = datos['Train'].cluster.to_numpy()[idx]
            solape = pd.Series(modelo.labels_[referencia==0]).value_counts().drop(-1,errors='ignore')
            urbano = solape.idxmax()
            assert solape.max()>(referencia==0).sum()/2
            for p,filas,pred in [('Train',idx,modelo.labels_),('Validation',np.arange(len(V)),predecir(modelo))]:
                z = datos[p].iloc[filas]
                mask = z.cluster.to_numpy()>0
                a,b = z.cluster.to_numpy()[mask],pred[mask]
                comun = b!=-1
                assert np.array_equal(np.unique(a),grupos)
                globales.append([p,rep,len(a),comun.sum(),100*comun.mean(),adjusted_rand_score(a,b),
                                 adjusted_rand_score(a[comun],b[comun]),urbano])
                asignaciones.append(z.loc[mask,['id','cluster']].assign(conjunto=p,rep=rep,etiqueta=b,urbano=b==urbano))
                candidatos = np.setdiff1d(np.unique(b),[-1,urbano])
                for h in grupos:
                    origen = a==h
                    n = origen.sum()
                    jac = {j:((b==j)&origen).sum()/((b==j)|origen).sum() for j in candidatos}
                    mejor = max(jac,key=jac.get)
                    ruido = (b[origen]==-1).sum()
                    absorbidas = (b[origen]==urbano).sum()
                    detalle.append([p,rep,h,n,mejor if jac[mejor]>0 else -1,jac[mejor],ruido,absorbidas,
                                    100*ruido/n,100*absorbidas/n,100*(ruido+absorbidas)/n])
        ari = pd.DataFrame(globales,columns=['conjunto','rep','n','comunes','cobertura_pct','ari','ari_comun','id_urbano'])
        repeticiones = pd.DataFrame(detalle,columns=['conjunto','rep','cluster','n','mejor_id','jaccard',
                             'ruido','absorbidas','ruido_pct','urbano_pct','salida_pct'])
        pd.concat(asignaciones).to_csv(destino/'asignaciones_replicas.csv',index=False)
        ari.to_csv(destino/'ari.csv',index=False)
        repeticiones.to_csv(destino/'jaccard.csv',index=False)
        return ari,repeticiones

    def estabilidad18():
        rng = np.random.default_rng(42)
        filas,detalle,registro,fragmentos = [],[],[],[]
        referencias = {p:u.set_index('id').grupo18 for p,u in p18.items()}
        for rep in range(1,11):
            idx = rng.choice(len(T),round(.8*len(T)),replace=False)
            assert len(idx)==len(np.unique(idx))==26434
            global_db = clone(original).fit(T[idx])
            train1 = global_db.labels_
            val1 = asignar18(global_db,V)
            orig = datos['Train'].cluster.to_numpy()[idx]
            regiones = {1:[],4:[]}
            urbano = []
            for j in np.unique(train1[train1>=0]):
                miembros = orig[train1==j]
                candidatos = miembros[miembros>=0]
                ganador,apoyo = -1,0
                if len(candidatos):
                    cnt = np.bincount(candidatos)
                    apoyo = cnt.max()
                    if 2*apoyo>len(candidatos):
                        ganador = cnt.argmax()
                if ganador in regiones:
                    regiones[ganador].append(j)
                if ganador==0:
                    urbano.append(j)
                fragmentos.append([rep,j,len(miembros),len(candidatos),ganador,apoyo])
            assert urbano and all(regiones.values())
            tr,va = train1.copy(),val1.copy()
            inicio = int(train1.max()+1)
            for h,ramas in regiones.items():
                mt,mv = np.isin(train1,ramas),np.isin(val1,ramas)
                modelo = clone(original).set_params(eps=750/radio).fit(T[idx[mt]])
                lt,lv = modelo.labels_,asignar18(modelo,V[mv])
                tr[mt] = np.where(lt<0,-1,lt+inicio)
                va[mv] = np.where(lv<0,-1,lv+inicio)
                inicio += int(lt.max()+1)
            assert (tr[train1<0]==-1).all() and (va[val1<0]==-1).all()
            # Solo después de predecir se consulta la pertenencia original de Validation.
            for p,z,prim,b in [('Train',datos['Train'].iloc[idx],train1,tr),('Validation',datos['Validation'],val1,va)]:
                mask = z.cluster.to_numpy()>0
                ids = z.id.to_numpy()[mask]
                a = referencias[p].loc[ids].to_numpy()
                pred = b[mask]
                absorbidas = np.isin(pred,urbano)
                ambas = (a>=0)&(pred>=0)
                filas.append([p,rep,len(a),ambas.sum(),100*ambas.mean(),adjusted_rand_score(a,pred),
                              adjusted_rand_score(a[ambas],pred[ambas]),absorbidas.sum(),100*absorbidas.mean(),
                              (pred<0).sum(),len(regiones[1]),len(regiones[4])])
                registro.append(pd.DataFrame(dict(particion=p,rep=rep,id=ids,referencia=a,global_rep=prim[mask],
                                                   final_rep=pred,absorcion=absorbidas)))
                candidatos = np.setdiff1d(np.unique(pred),[-1,*urbano])
                for h in ids18:
                    grupo = a==h
                    jac = max(((pred==j)&grupo).sum()/((pred==j)|grupo).sum() for j in candidatos)
                    detalle.append([p,rep,h,jac,100*(pred[grupo]<0).mean(),100*absorbidas[grupo].mean()])
        ar = pd.DataFrame(filas,columns=['conjunto','rep','n','comunes','cobertura_pct','ari','ari_comun',
                                         'absorciones','absorbidas_pct','ruido','ramas_1','ramas_4'])
        ind = pd.DataFrame(detalle,columns=['conjunto','rep','grupo','jaccard','ruido_pct','urbano_pct'])
        pd.concat(registro).to_csv(salida18/'asignaciones_replicas.csv',index=False)
        pd.DataFrame(fragmentos,columns=['rep','rama','n','con_referencia','region','apoyo']).to_csv(salida18/'ramas.csv',index=False)
        ar.to_csv(salida18/'estabilidad.csv',index=False)
        ind.to_csv(salida18/'jaccard.csv',index=False)
        return ar,ind

    np.testing.assert_array_equal(predecir(original), datos["Validation"].cluster)
    return remuestreo(), estabilidad18()
