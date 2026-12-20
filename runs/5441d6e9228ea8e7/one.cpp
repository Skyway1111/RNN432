// One-shot Linux client for trusted, host-native packed tables. No Python runtime.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

extern "C" long query(const double*,const void*,const void*,double*,void*,void*,int);
extern "C" long iid(int,int,const double*,float*,int,unsigned long*,int*);

static bool read_exact(const char *path,void *dst,size_t n) {
    FILE *f=std::fopen(path,"rb");
    if (!f) return false;
    bool ok=std::fread(dst,1,n,f)==n && std::fgetc(f)==EOF;
    std::fclose(f);
    return ok;
}

int main(int argc,char **argv) {
    double w[432],z[8]{};
    if (argc<4 || !read_exact(argv[2],w,sizeof(w))) return 1;
    if (std::strcmp(argv[1],"fresh")==0) {
        unsigned long state[32];
        if (argc!=6 || !read_exact(argv[3],state,sizeof(state))) return 1;
        int n=std::atoi(argv[4]),tile=std::atoi(argv[5]),out[3];
        if (n<=0 || n%16 || (tile!=4 && tile!=8)) return 1;
        long ns=iid(5,tile,w,nullptr,n,state,out);
        std::printf("%.17g %ld\n",out[0]/double(n),ns);
        return 0;
    }
    bool hybrid=std::strcmp(argv[1],"H")==0;
    if (!hybrid && std::strcmp(argv[1],"P")) return 1;
    struct stat st;
    int fd=open(argv[3],O_RDONLY);
    if (fd<0 || fstat(fd,&st) || st.st_size<64) return 1;
    auto *buf=static_cast<const int *>(mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0));
    if (buf==MAP_FAILED || (hybrid && (buf[0]<4 || 4L*buf[0]+32>st.st_size))) return 1;
    const int *p=hybrid ? buf+4 : buf;
    long ns=query(w,p,hybrid ? p+buf[0] : nullptr,z,nullptr,nullptr,0);
    if (ns<0) return 1;
    std::printf("%.17g %ld\n",hybrid ? z[0]/6.+z[4]*(5./6.) : z[0],ns);
    munmap(const_cast<int *>(buf),st.st_size);
    close(fd);
}
