from ase.io import read, gaussian
from ase.calculators.gaussian import Gaussian
from xtb.ase.calculator import XTB

REFERENCE_ENERGIES ={"wb97x/6-31G*":{ 
                                        1: -13.62222753701504,
                                        6: -1029.4130839658328,
                                        7: -1484.8710358098756,
                                        8: -2041.8396277138045,
                                        9: -2712.8213146878606,
                                    }
                    }

def get_molecular_reference_energy(atomic_numbers,level='wb97x/6-31G*'):
    molecular_reference_energy = 0
    for atomic_number in atomic_numbers:
        molecular_reference_energy += REFERENCE_ENERGIES[level][atomic_number]
    return molecular_reference_energy

def xyz2gjf(xyzfile, gjffile, method="wb97x", basis="6-31G*", use_d3=False):
    mols = read(xyzfile,index=":")
    basename=gjffile[:-4]

    for mid,mol in enumerate(mols[:1]):
        with open(basename+f"-{mid}.gjf", 'w') as f:
            if use_d3:
                gaussian.write_gaussian_in(f, mol, properties=['energy','force'],basis=basis,method=method,charge=0, mult=1, extra="EmpiricalDispersion=GD3" )
            else:
                gaussian.write_gaussian_in(f, mol, properties=['energy','force'],basis=basis,method=method,charge=0, mult=1 )

    return 

def DFT_energy(xyzfile, method="wb97x", basis="6-31G*", use_d3=False):
    print (xyzfile)
    xyz2gjf(xyzfile, f"{xyzfile[:-4]}.gjf", method=method, basis=basis, use_d3=use_d3)
    mols=read(xyzfile,index=":")
    import os
    with open (f"{xyzfile[:-4]}.dft",'w') as f:
        for mid,mol in enumerate(mols[:1]): 
            try:
                #os.system('g16 '+f"{xyzfile[:-4]}-{mid}.gjf")
                mol=read(f"{xyzfile[:-4]}-{mid}.log",format='gaussian-out')
                energy=mol.get_potential_energy()
                f.write(f'Energy of {mid}: {energy}\n')
            except Exception as e:
                f.write(f'Energy of {mid}: Failed {e}\n')
    return

def DFT_energy_parallel(xyzfiles, method="wb97x", basis="6-31G*", use_d3=False, nprocs=14):
    from multiprocessing import Pool,Queue,Manager,Process
    manager=Manager()
    DQueue=manager.Queue()
    njobs=len(xyzfiles)
    p=Pool(nprocs)
    resultlist=[]

    for i in range(njobs):
        result=p.apply_async(DFT_energy,(xyzfiles[i],method,basis,use_d3))
        resultlist.append(result)

    for i in range(len(resultlist)):
        tmp=resultlist[i].get()
        print (tmp)
    p.terminate()
    p.join()
    print (f'DFT calculation finished!')
    return

def XTB_energy(xyzfile, method="GFN2-xTB", charge=0, mult=1):
    """
    Compute energies for all frames in xyzfile using ASE XTB calculator (xtb-python).
    Writes per-frame results to {xyzfile[:-4]}.dft, one line per frame:
      Energy of {mid}: {energy}
    On failure the line records the exception.
    """
    print(xyzfile)
    try:
        mols = read(xyzfile, index=":")
    except Exception as e:
        print(f"Failed to read {xyzfile}: {e}")
        return

    calc_kwargs = {"method": method, "charge": charge, "nprocs": 1}
    # ASE XTB ignores multiplicity; kept for API compatibility
    with open(f"{xyzfile[:-4]}.dft", "w") as f:
        for mid, mol in enumerate(mols):
            try:
                calc = XTB(**calc_kwargs)
                mol.calc=calc
                energy = mol.get_potential_energy()
                f.write(f"Energy of {mid}: {energy}\n")
            except Exception as e:
                f.write(f"Energy of {mid}: Failed {e}\n")
    return


def XTB_energy_parallel(xyzfiles, method="GFN2-xTB",  nprocs=14):
    from multiprocessing import Pool,Queue,Manager,Process
    manager=Manager()
    DQueue=manager.Queue()
    njobs=len(xyzfiles)
    p=Pool(nprocs)
    resultlist=[]

    for i in range(njobs):
        result=p.apply_async(XTB_energy,(xyzfiles[i],method,0,1))
        resultlist.append(result)

    for i in range(len(resultlist)):
        tmp=resultlist[i].get()
        print (tmp)
    p.terminate()
    p.join()
    print (f'DFT calculation finished!')
    return
