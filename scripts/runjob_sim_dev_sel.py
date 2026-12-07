import os
import argparse
import time
from sys import platform


def runjobs():
    """
        Function to be run in a Sun Grid Engine / SLURM queuing system. For testing the output, run it like
        python runjob_sim_dev_sel.py --test 1
    """

    #--------------------------------------------------------------------------
    # Test commands option
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", "-t", type=int, default=0)
    parser.add_argument("--cluster_", help=" String", default='burg')
    parser.add_argument('--n_ori', '-no', help='number of orientations',type=int, default=8)
    parser.add_argument('--n_phs', '-np', help='number of phases',type=int, default=8)
    parser.add_argument('--n_seeds', '-ns', help='number of seeds (ff_inp_seed=0..n_seeds-1)',type=int, default=20)
    parser.add_argument('--gb', '-g', help='number of gbs per cpu',type=int, default=1)
    parser.add_argument('--static', '-st', help='1 = static inputs (8 snapshots per grating period)',type=int, default=0)
    parser.add_argument('--saverates', '-r', help='pass -r True to sim_dev_sel.py',type=int, default=0)

    args2 = parser.parse_args()
    args = vars(args2)

    cluster = str(args["cluster_"])
    n_ori = int(args['n_ori'])
    n_phs = int(args['n_phs'])
    n_seeds = int(args['n_seeds'])
    gb = int(args['gb'])
    saverates = int(args['saverates'])
    static = int(args['static'])

    if (args2.test):
        print ("testing commands")

    #--------------------------------------------------------------------------
    # Which cluster to use

    if platform=='darwin':
        cluster='local'

    currwd = os.getcwd()

    #--------------------------------------------------------------------------
    # Ofiles folder

    user = os.environ["USER"]

    if cluster=='haba':
        path_2_package="/rigel/theory/users/"+user+"/OrientationSSB/scripts"
    elif cluster=='moto':
        path_2_package="/moto/theory/users/"+user+"/OrientationSSB/scripts"
    elif cluster=='burg':
        path_2_package="/burg/theory/users/"+user+"/OrientationSSB/scripts"
    elif cluster=='axon':
        path_2_package="/home/"+user+"/OrientationSSB/scripts"
    elif cluster=='local':
        path_2_package="/Users/tuannguyen/OrientationSSB/scripts"

    ofilesdir = path_2_package + "/Ofiles/"

    if not os.path.exists(ofilesdir):
        os.makedirs(ofilesdir)

    time.sleep(0.2)

    for seed in range(n_seeds):
        #--------------------------------------------------------------------------
        # Make SBATCH
        inpath = currwd + "/sim_dev_sel.py"
        c1 = "{:s} -s {:d} -no {:d} -np {:d}".format(inpath,seed,n_ori,n_phs)
        if saverates:
            c1 += " -r True"   # NB: argparse type=bool, any non-empty string is True

        if static:
            c1 += " -st True"

        jobname="{:s}{:s}_seed={:d}".format('sim_dev_sel','_static' if static else '',seed)

        if not args2.test:
            jobnameDir=os.path.join(ofilesdir, jobname)
            text_file=open(jobnameDir, "w");
            os. system("chmod u+x "+ jobnameDir)
            text_file.write("#!/bin/sh \n")
            if cluster=='haba' or cluster=='moto' or cluster=='burg':
                text_file.write("#SBATCH --account=theory \n")
            text_file.write("#SBATCH --job-name="+jobname+ "\n")
            # Measured on a laptop with 1 thread: dynamic ~8.5 s, static ~57 s wall; ~0.5 GB peak RSS.
            text_file.write("#SBATCH -t {:s}  \n".format("0-0:10" if static else "0-0:05"))
            text_file.write("#SBATCH --mem-per-cpu={:d}gb \n".format(gb))
            text_file.write("#SBATCH -c 1 \n")
            text_file.write("#SBATCH -o "+ ofilesdir + "/%x.%j.o # STDOUT \n")
            text_file.write("#SBATCH -e "+ ofilesdir +"/%x.%j.e # STDERR \n")
            # Keep BLAS single-threaded: with default threading (8 cores) the run used ~260 s of
            # CPU vs ~8 s single-threaded (oversubscription on small 900x900 matvecs).
            text_file.write("export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \n")
            text_file.write("python  -W ignore " + c1+" \n")
            text_file.write("echo $PATH  \n")
            text_file.write("exit 0  \n")
            text_file.close()

            if cluster=='axon':
                os.system("sbatch -p burst " +jobnameDir);
            else:
                os.system("sbatch " +jobnameDir);
        else:
            print (c1)


if __name__ == "__main__":
    runjobs()
